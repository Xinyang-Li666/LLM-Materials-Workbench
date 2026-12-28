"""Read one collected DeePMD PT member. No model deserialization or acceptance."""
from math import isfinite
import re


def _curve(content, train=True):
    header = None
    previous = -1
    rows = 0
    for line in content.decode("utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            fields = line[1:].split()
            if fields[:1] == ["step"]:
                if header is not None or len(fields) < 2 or len(set(fields)) != len(fields):
                    raise ValueError("曲线列名重复或缺失，续训片段须先分别核对")
                header = fields[1:]
                if train and not any(k.endswith("_trn") for k in header):
                    raise ValueError("缺少训练误差列")
            continue
        fields = line.split()
        if not header or len(fields) != len(header)+1 or not re.fullmatch("[0-9]+", fields[0]):
            raise ValueError("曲线表头、步数或列数不符")
        step = int(fields[0])
        values = [float(x) for x in fields[1:]]
        if step <= previous or not all(isfinite(x) for x in values):
            raise ValueError("训练步数未递增或曲线存在非有限值，需核对缺失标签等原因")
        rows += 1
        previous = step
    if not rows:
        raise ValueError("曲线为空")
    return dict(step=previous, metrics=dict(zip(header, values)), rows=rows)


def analyze(files: dict[str, bytes], options: dict) -> dict:
    """Caller binds seed, successful scheduler attempt and optional artifact digest."""
    if not isinstance(options, dict) or options.keys() - {"expected_steps", "model_sha256"}:
        raise ValueError("未知的训练回收参数")
    expected = options.get("expected_steps")
    digest = options.get("model_sha256")
    if type(expected) is not int or expected <= 0:
        raise ValueError("须提供已核实的目标训练步数")
    if digest is not None and (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
        raise ValueError("模型摘要格式错误")
    if not isinstance(files, dict) or not all(isinstance(files.get(k), bytes)
                                              for k in ("lcurve.out", "train.stderr.log")):
        raise ValueError("缺少 lcurve.out 或 train.stderr.log")
    curve = _curve(files["lcurve.out"])
    if curve["step"] != expected:
        raise ValueError("学习曲线末步与目标不符")
    batch = saved = None
    done = False
    for line in files["train.stderr.log"].decode("utf-8-sig").splitlines():
        if re.search(r"Traceback \(most recent call last\)|\b(ERROR|FATAL|RuntimeError|Killed)\b", line):
            raise ValueError("训练日志含异常，需核对")
        info = re.match(r"^(?:\[[^\]]+\]\s+)?DEEPMD INFO\s+(.*)$", line)
        if not info:
            continue
        message = info[1].strip()
        progress = re.match(r"Batch\s+(\d+):\s+trn:\s+\S", message)
        checkpoint = re.fullmatch(r"Saved model to (?:\S*/)?model\.ckpt-(\d+)\.pt", message)
        if progress:
            if done or (batch is not None and int(progress[1]) <= batch):
                raise ValueError("存在重复或跨段训练记录")
            batch = int(progress[1])
            saved = None
        elif checkpoint:
            if done:
                raise ValueError("完成标记后出现其他模型")
            saved = int(checkpoint[1])
        elif message.startswith("Trained model has been saved to:"):
            if (done or batch != expected or saved != expected or
                    not re.fullmatch(r"Trained model has been saved to: (?:\S*/)?model\.ckpt", message)):
                raise ValueError("训练末步、检查点或结束标记冲突")
            done = True
    if not done:
        raise ValueError("缺少正式训练结束标记")
    validation = None
    if "val.log" in files:
        if not isinstance(files["val.log"], bytes):
            raise ValueError("验证日志类型不符")
        validation = _curve(files["val.log"], train=False)
        if validation["step"] > expected:
            raise ValueError("验证步数超出本次训练范围")
    return dict(training_completed=True, scientific_acceptance=False, final_step=expected,
                final_metrics=curve["metrics"], curve_rows=curve["rows"], model_sha256=digest,
                last_validation=validation,
                notice="仅核对单成员曲线和训练日志。模型摘要由调用方核实，未加载权重。批次误差与完整验证分列，均不能替代独立测试。")
