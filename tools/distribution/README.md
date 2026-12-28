# LLM-Materials-Workbench

本测试版不含个人数据库、私有加速部署和凭证。个人 Gemini 中继已停用。可选数据接入见 [本地数据说明](docs/operations/private-release.md)。本轮只做离线检查，未联验真实集群和付费模型。

## 科研计算 Agent · 计算方法和模型选择

方法目录收录 14 项，含 4 项计算配方、1 项分析入口、3 项离线处理和 6 项指导。新增热膨胀、DeepMD 训练与两相、三相共存的准备示例。准备输入不会提交远端作业。

先用 `llm-materials methods --query MSD` 检索，再用 `llm-materials methods --show 方法ID` 核对输入、单位和适用条件。方法参考 docs/operations/computation-methods.md。
新委托或明确要求换模型时，先刷新当前宿主可选模型和推理强度，用 `llm-materials recommend-models --catalog models.json` 生成建议，见 docs/operations/model-recommendations.md。确认后再通过原绑定流程登记。不得静默替换在途模型，不把建议当成真实派发回执。


材料科研工作台的 Windows 公开测试版。工作台提供本地报告、材料数据、工具目录和科研协作轨迹，随包安装材料计算编排与 LLM-MatGen。

## 快速试用

1. 到 [Releases](https://github.com/Xinyang-Li666/LLM-Materials-Workbench/releases) 下载 Windows x64 ZIP 与 SHA-256 文件。
2. 使用 Windows x64 和 Python 3.11 x64。安装时需要访问获准的 Python 软件源。
3. 解压到普通用户的新目录，在 PowerShell 运行：

   ~~~powershell
   powershell -NoProfile -File .\Deploy.ps1
   ~~~

4. 在浏览器打开终端显示的环回地址，按提示完成首次配对。进入演示项目后打开主报告和数据出处。

可以把 ZIP 和这句话交给能执行本机命令的 Agent。

> 请按包内 AGENTS.md 部署 LLM-Materials-Workbench，用合成演示验收，并回报版本、地址和部署回执。

只验安装时加 `-VerifyOnly`。此模式验收并退出；正常启动会保持工作台运行。停止时在启动终端按 Ctrl+C。无需安装 Node 或单独安装 MatGen。

## 接入 SciCrucible

[下载 SciCrucible v2.1.0](https://github.com/Xinyang-Li666/SciCrucible/releases/tag/v2.1.0)。它是可选的文献建库工具。经过 SciCrucible 复核和正式导出的记录，可由工作台导入。若同时绑定证据清单与原件目录，记录详情可以打开 PDF 原页。详见包内 [接入说明](docs/scicrucible.md)。

## 试用范围

本版验收以单机演示和合成资料为准。真实模型和计算服务器需要用户自行配置和验收。MCP HTTP 暂未列入首发支持范围。数据包独立交付，公开 ZIP 带合成演示项目。

请在 [GitHub Issues](https://github.com/Xinyang-Li666/LLM-Materials-Workbench/issues) 反馈版本、出错步骤及脱敏回执。
