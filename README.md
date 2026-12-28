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

## 交给 Agent 安装和接入

可以把下面的完整提示词交给能读取文件、执行本机命令并访问下载页的 Agent。部署验收仅使用合成资料，不需要提供私人文献或真实科研数据。

| 部分 | 接收方需要准备什么 | 当前范围 |
| --- | --- | --- |
| 工作台安装 | [v0.2.0-beta.1 Windows x64 ZIP 和配套 .sha256](https://github.com/Xinyang-Li666/LLM-Materials-Workbench/releases/tag/v0.2.0-beta.1)、Windows x64、Python 3.11 x64、可访问的依赖源 | 按包内 AGENTS.md 运行 Deploy.ps1；MatGen 已随包提供 |
| SciCrucible 文献建库 | 单独下载 [SciCrucible v2.1.0](https://github.com/Xinyang-Li666/SciCrucible/releases/tag/v2.1.0)，阅读其 Agent 指南和工作台 [docs/scicrucible.md](docs/scicrucible.md) | 合成建库、导入和出处回查已联验；实时文献证据查询需单独验收；共享知识库和三个材料数据库是独立资料包 |
| 跨项目长期记忆 | 按实际接口准备 TiMem 相关组件、PostgreSQL、Qdrant 服务、本地 BGE-M3 模型及运行依赖，并初始化存储、索引和项目绑定 | 已包含记忆召回和详情接口；v0.2.0-beta.1 尚未在空白 Windows 环境完成记忆后端部署联验，客户端依赖不等于已部署服务 |

复制以下整段给 Agent：

~~~text
请协助我安装 LLM-Materials-Workbench，并按实际可用能力接入 SciCrucible 和跨项目长期记忆。先阅读下载包内的指南，复用已有有效环境和配置，不覆盖既有数据。全程仅使用合成资料验收，不启动真实科研计算，不导入私人文献；不要在聊天、日志或回执中输出凭证。

一、工作台安装
1. 打开 https://github.com/Xinyang-Li666/LLM-Materials-Workbench/releases/tag/v0.2.0-beta.1 ，下载 LLM-Materials-Workbench-v0.2.0-beta.1-windows-x64.zip 和同名 .zip.sha256。核对 ZIP 的 SHA-256 与配套文件一致；不一致则停止使用该下载。
2. 确认本机是 Windows x64，具有 Python 3.11 x64，并能访问获准的依赖源。摘要通过后解压到普通用户的新目录，完整阅读包内 AGENTS.md，按其指引执行 Deploy.ps1。MatGen 已随包提供，不要求我另行安装 MatGen 或提供开发者本机目录。
3. 打开启动终端实际给出的本机访问地址，完成首次配对；需要我在本机操作时明确提示，不替我编造配对成功。打开自带合成项目，检查主报告及数据出处，保存并回报实际访问地址、版本和部署回执。不要把安装成功当作模型或计算服务器已验收。

二、SciCrucible 合成文献建库与工作台导入
1. 从 https://github.com/Xinyang-Li666/SciCrucible/releases/tag/v2.1.0 单独下载 SciCrucible v2.1.0，阅读它的 Agent 指南，以及工作台公开仓库或安装资料中的 docs/scicrucible.md：
   https://github.com/Xinyang-Li666/LLM-Materials-Workbench/blob/main/docs/scicrucible.md
   按实际指南配置，不把可选组件或独立数据包说成已随工作台安装。
2. 用 SciCrucible 自带的合成 PDF 完成建库、模拟审核和正式导出。按工作台指南使用正式导入入口，保留字段、单位、来源目录和证据清单绑定；在同一目标项目中按指南重复导入同一份导出两次，复用规定的导入任务标识，确认最终仍只有一条记录。
3. 在工作台打开该记录详情，核对 3.6 µm/s、300 K，以及模拟审核后的 completed 状态；检查引文和出处，并实际打开 PDF 第 1 页。分别记录数值、单位、状态、去重和原页回查的验证结果，不把合成审核当作真实论文审核。
4. 这条“合成建库—导出—导入—出处回查”路径已有联验记录，但仍要报告我这台机器的实际结果。实时文献证据查询需单独检查配置、正式调用及返回来源；不能用导入成功替代实时查询通过。缺少所需模型服务、知识库或其他配置时如实记录，并继续完成可用部分。共享知识库和三个材料数据库是独立资料包，不视为这两个软件下载后自动具备的内容。

三、跨项目长期记忆
1. 工作台已包含记忆召回和详情接口，但 v0.2.0-beta.1 尚未在空白 Windows 环境完成记忆后端的部署联验。先检查发行包和现有环境的实际接口、依赖及配置，再确定需要补齐的 TiMem 相关组件、PostgreSQL、Qdrant 服务、本地 BGE-M3 模型及运行依赖。
2. 依据实际说明与兼容性要求准备这些组件，核对服务可连接、模型可加载，然后初始化存储和索引，并完成项目绑定。不要把 Python 客户端依赖写成已经部署并运行的数据库或服务；不要编造兼容版本、一键安装命令或发行包没有提供的初始化入口。
3. 用两个临时合成项目 A、B 验收：A 通过正式流程写入一条带出处的记忆并取得所需批准；B 通过 harness.services.knowledge.scoped_recall 按问题召回。按返回的记忆 ID 读取详情、回查出处，核对跨项目可见范围，再重启相关服务/工作台并复查。使用实际项目绑定和批准记录，不通过直接改库或伪造回执绕过流程。
4. 如果缺少初始化、写入、批准、项目绑定或详情读取入口，回报实际卡点、已检查的接口和最小剩余步骤，不宣称整条记忆链通过。不要因此放弃工作台安装、SciCrucible 导入等其他可用部分。

最后分别汇报四项：
- 工作台安装
- SciCrucible 材料导入
- 实时文献查询
- 跨项目记忆

每项写清实际版本（含相关组件）、通过/部分通过/未通过/未执行状态、回执或证据路径、剩余步骤。只有实际执行成功的步骤才能标为通过，历史联验不替代本机验收。所有验收仅使用合成资料。
~~~

## 接入 SciCrucible

[下载 SciCrucible v2.1.0](https://github.com/Xinyang-Li666/SciCrucible/releases/tag/v2.1.0)。它是可选的文献建库工具。经过 SciCrucible 复核和正式导出的记录，可由工作台导入。若同时绑定证据清单与原件目录，记录详情可以打开 PDF 原页。详见 [接入说明](docs/scicrucible.md)。

## 试用范围

本版验收以单机演示和合成资料为准。真实模型和计算服务器需要用户自行配置和验收。MCP HTTP 暂未列入首发支持范围。数据包独立交付，公开 ZIP 带合成演示项目。

请在 [GitHub Issues](https://github.com/Xinyang-Li666/LLM-Materials-Workbench/issues) 反馈版本、出错步骤及脱敏回执。
