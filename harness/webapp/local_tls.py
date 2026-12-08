"""Private, reusable TLS identity for the local workbench."""

import ipaddress
import os
import ssl
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from filelock import FileLock

HOST = "127.0.0.1"


def _windows_sid():
    import win32api
    import win32con
    import win32security as sec

    token = sec.OpenProcessToken(win32api.GetCurrentProcess(), win32con.TOKEN_QUERY)
    try:
        return sec.GetTokenInformation(token, sec.TokenUser)[0]
    finally:
        token.Close()


def local_principal():
    if os.name == "nt":
        import win32security as sec

        return sec.ConvertSidToStringSid(_windows_sid())
    return f"uid-{os.geteuid()}"


def path_owner(path):
    if os.name == "nt":
        import win32security as sec

        sd = sec.GetFileSecurity(str(path), sec.OWNER_SECURITY_INFORMATION)
        return sec.ConvertSidToStringSid(sd.GetSecurityDescriptorOwner())
    return f"uid-{path.stat().st_uid}"


def _private_directory(path):
    if path != path.resolve() or path.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("证书目录须位于仓库外，并使用本机真实路径")
    if path.drive.startswith("\\\\"):
        raise ValueError("证书目录须位于本机")
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        path.mkdir(mode=0o700, exist_ok=True)
        if path_owner(path) != local_principal() or path.stat().st_mode & 0o077:
            raise ValueError("请指定当前用户独占的证书目录（0700）")
        return

    import pywintypes
    import win32file
    import win32security as sec

    sid = local_principal()
    attrs = sec.SECURITY_ATTRIBUTES()
    attrs.SECURITY_DESCRIPTOR = sec.ConvertStringSecurityDescriptorToSecurityDescriptor(
        f"O:{sid}D:P(A;OICI;FA;;;{sid})", sec.SDDL_REVISION_1
    )
    try:
        win32file.CreateDirectory(str(path), attrs)
    except pywintypes.error as exc:
        if exc.winerror != 183:  # ERROR_ALREADY_EXISTS
            raise
    sd = sec.GetFileSecurity(str(path), sec.DACL_SECURITY_INFORMATION)
    acl = sd.GetSecurityDescriptorDacl()
    if (
        not path.is_dir()
        or path_owner(path) != sid
        or acl is None
        or not sd.GetSecurityDescriptorControl()[0] & sec.SE_DACL_PROTECTED
        or any(sec.ConvertSidToStringSid(acl.GetAce(i)[2]) != sid for i in range(acl.GetAceCount()))
    ):
        raise ValueError("请指定一个新的专用证书目录，或当前用户独占的受保护目录")


def _generate(cert, key):
    private = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, HOST)])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(private.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(HOST))]),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(private, hashes.SHA256())
    )
    descriptor = os.open(
        key, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o600
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(
                private.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                )
            )
        with cert.open("xb") as stream:
            stream.write(certificate.public_bytes(serialization.Encoding.PEM))
    except BaseException:
        key.unlink(missing_ok=True)
        raise


def certificate_paths(directory=None, cert=None, key=None):
    if (cert is None) != (key is None):
        raise ValueError("--cert 和 --key 必须同时指定")
    if cert is None:
        default = (
            Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "LLM-Materials/workbench-tls"
        )
        directory = Path(directory or default).absolute()
        _private_directory(directory)
        cert, key = directory / "cert.pem", directory / "key.pem"
        with FileLock(directory / "generation.lock", timeout=10):
            if not cert.exists() and not key.exists():
                _generate(cert, key)
            for path in (cert, key):
                if path.resolve() != path or path.stat().st_nlink != 1:
                    raise ValueError("证书目录中存在无效的文件链接")
            if os.name == "nt":
                import win32security as sec

                acl = sec.GetFileSecurity(str(key), sec.DACL_SECURITY_INFORMATION)
                dacl = acl.GetSecurityDescriptorDacl()
                if dacl is None or any(
                    sec.ConvertSidToStringSid(dacl.GetAce(i)[2]) != local_principal()
                    for i in range(dacl.GetAceCount())
                ):
                    raise ValueError("私钥需要当前用户独占的访问权限")
            elif key.stat().st_mode & 0o077:
                raise ValueError("私钥权限须为 0600")
    cert, key = Path(cert), Path(key)
    for path in (cert, key):
        if not path.is_file():
            raise ValueError(f"缺少 TLS 文件 {path}")
    ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key, password=lambda: b"")
    certificate = x509.load_pem_x509_certificate(cert.read_bytes())
    try:
        names = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        raise ValueError("证书缺少 127.0.0.1 的 IP SAN") from None
    now = datetime.now(UTC)
    if (
        ipaddress.ip_address(HOST) not in names.get_values_for_type(x509.IPAddress)
        or not certificate.not_valid_before_utc <= now < certificate.not_valid_after_utc
    ):
        raise ValueError("证书须在有效期内并包含 127.0.0.1 的 IP SAN")
    return cert, key, certificate.fingerprint(hashes.SHA256()).hex()
