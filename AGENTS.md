# 部署材料科研工作台公开测试版

1. 核对用户收到的 ZIP SHA-256，解压到新目录。使用 Windows x64 普通用户和 CPython 3.11 x64。缺少 Python 时，请从组织软件源或 Python 官方发布来源按本机政策安装，再继续。
2. 从 README 的 Releases 下载对应 ZIP 后，在解压目录调用 `powershell -NoProfile -File .\Deploy.ps1`。如需要指定 Python，可加 `-Python <绝对路径>`。由脚本在私有 venv 从锁定来源安装依赖。默认环回端口 18450，可用 `-Port` 另选空闲端口。
3. 读取 deploy-receipt.json，核对安装、Python 依赖、MatGen 结构导出、演示访问和重启状态。正常方式会在终端运行演示。按终端的一次性流程配对，点开演示主报告和数据出处，将访问地址、版本、回执路径回告用户。不要把短码或 cookie 发到聊天。
4. 失败时报告阶段和回执位置。如端口冲突，选择其他空闲环回端口。不要补装未锁定的依赖或更改脚本执行策略。既有正式项目继续沿用原目录和工作台入口。

## 计算方法和模型选择

先用 `llm-materials methods --query MSD` 检索，再用 `llm-materials methods --show 方法ID` 核对输入、单位和适用条件。方法参考 docs/operations/computation-methods.md。
新委托或明确要求换模型时，先刷新当前宿主可选模型和推理强度，用 `llm-materials recommend-models --catalog models.json` 生成建议，见 docs/operations/model-recommendations.md。确认后再通过原绑定流程登记。不得静默替换在途模型，不把建议当成真实派发回执。
