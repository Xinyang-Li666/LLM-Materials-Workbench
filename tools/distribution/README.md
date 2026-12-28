# LLM-Materials Workbench · 材料科研工作台

**用对话安排研究，在本机浏览器里看数据、追踪计算、核对结论。** 工作台把一项研究的主报告、材料数据、知识来源和 Agent 协作记录放在一起。接手旧课题时，可以从报告里的结论往回查，找到支撑它的数据和原始出处。

[下载 Windows 测试版](https://github.com/Xinyang-Li666/LLM-Materials-Workbench/releases/tag/v0.2.0-beta.1) · [计算方法目录](docs/operations/computation-methods.md) · [文献接入](docs/scicrucible.md) · [反馈问题](https://github.com/Xinyang-Li666/LLM-Materials-Workbench/issues)

> **第一次用，下载工作台就够了。** 它已包含计算编排程序和 LLM-MatGen。内置合成演示无需真实论文、计算服务器或付费模型。只想在脚本或终端里做计算，可以直接使用 [LLM-Materials Computation](https://github.com/Xinyang-Li666/LLM-Materials-Computation)。

## 它能帮你做什么

| 研究中遇到的问题 | 在工作台里看什么 | 可以怎样让 Agent 帮忙 |
| --- | --- | --- |
| 上一次研究做到哪了？ | **项目与主报告**，查看研究目标、主要结果、证据和待解决问题 | 归纳已确认的结论，指出还缺什么证据 |
| 不同论文的数据能直接比较吗？ | **材料库**，选择数据集，查看成分、条件、物性表和已生成的图 | 按温度、单位、实验或模拟来源分组，再画趋势图 |
| 这个数值出自哪一页？ | **知识库与来源详情**，查文献、Wiki 和已接入的记忆 | 回查原始引文。绑定原件与证据清单后可定位 PDF 原页 |
| 没写过计算脚本，怎么开始？ | **工具库与计算方法**，查看工具用途、输入要求和可复用示例 | 从现有方法中选择，列出需要补充的输入，先生成准备方案 |
| 哪些任务还没结束？ | **计算任务**，查看模拟内容、状态、作业号和最近更新时间 | 根据台账和调度回执核对进度，区分计算完成与结果验收 |
| 谁在做什么，结论怎么来的？ | **协作轨迹**，查看已登记的角色、轮次、提案和交接结果 | 对照独立方案，说明分歧与选择依据 |
| 这次的经验下次还能用吗？ | **RSI 复盘**，整理可复用的经验、脚本和计算实例候选 | 按需发起复盘，人工审核后再纳入共享内容 |

工作台负责展示和追溯。新增数据、制定方案、修改报告和安排计算主要通过对话完成。只有接入相应的数据源、模型或执行环境后，页面才会显示自己的研究记录。

## LLM-MatGen · 项目沿革与致谢

特别感谢 [@wyz-eceshi](https://github.com/wyz-eceshi) 在[原版 LLM-MatGen](https://github.com/Xinyang-Li666/LLM-MatGen) 基础上持续投入开发，进一步拓展了材料晶体结构建模能力。也感谢所有为 LLM-MatGen 贡献代码、文档和使用反馈的同事。

如果你正在构建缺陷、晶界、异质界面或位错模型，欢迎查看 [@wyz-eceshi 维护的 LLM-MatGen](https://github.com/wyz-eceshi/LLM-MatGen) 及其[发布记录](https://github.com/wyz-eceshi/LLM-MatGen/releases)。该扩展项目提供 11 类结构生成器，支持导出 POSCAR、CIF 和 LAMMPS data 文件。

本仓库随附的 LLM-MatGen 版本为 **0.5.0**，详见[集成来源](packages/llm_matgen/UPSTREAM.toml)。两个仓库独立发布，版本号不能直接比较。扩展项目中的功能请以对应版本的说明为准。

## 先看一次演示

准备 Windows x64、Python 3.11 x64 和可访问的 Python 依赖源。使用发布包无需 Node.js。

**让本机 Agent 安装**　复制下面这段即可。

> 请从 https://github.com/Xinyang-Li666/LLM-Materials-Workbench/releases/tag/v0.2.0-beta.1 下载 Windows x64 ZIP 和同名 .sha256，核对摘要后解压到新目录。先读包内 AGENTS.md，按说明运行 Deploy.ps1。只使用合成项目，打开主报告并追溯一条数据来源。告诉我访问地址、配对步骤和部署回执位置。不要接入私人数据或提交计算。

**自己安装**　从发布页下载 `LLM-Materials-Workbench-v0.2.0-beta.1-windows-x64.zip` 和同名 `.zip.sha256`，不要选 GitHub 自动生成的 Source code。在下载目录打开 PowerShell，确保目标目录尚不存在。

~~~powershell
$zip = 'LLM-Materials-Workbench-v0.2.0-beta.1-windows-x64.zip'
$expected = ((Get-Content -LiteralPath "$zip.sha256" -Raw).Trim() -split '\s+')[0]
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'SHA-256 mismatch' }
if (Test-Path .\MaterialsDemo) { throw 'Choose a new directory' }
Expand-Archive -LiteralPath $zip -DestinationPath .\MaterialsDemo
Set-Location .\MaterialsDemo
powershell -NoProfile -File .\Deploy.ps1
~~~

打开终端显示的本机地址，按提示配对。先读演示项目的主报告，再打开一条记录查看来源，最后核对 `deploy-receipt.json`。只检查安装可使用 `-VerifyOnly`，正常运行时保留终端，按 Ctrl+C 停止。

## 从演示走到自己的课题

例如，你想知道陶瓷热导率与热膨胀系数能否兼顾。接入自己的数据后，可以先这样提问。

> 请查找有热导率和热膨胀系数的配方。先说明哪些样品的温度、测试条件可比，再把实验和模拟分开绘图。挑出值得复核的配方，附原始出处。缺失值留空，本轮不提交计算。

如果证据不足，再让 Agent 准备计算方案。一次人机共研通常按下面的顺序推进。

**明确问题 → 查找证据 → 研究者独立提案 → 负责人综合 → 确认方案 → 工程执行与回收 → 验收并更新主报告**

后续轮次可以引用已验收结果。限时自动研究仍受已批准的范围、预算、并发和截止时间约束。RSI 可按需发起，适合把多轮研究中验证过的做法整理给其他课题复用。

## 哪些组件需要另配

| 目标 | 需要准备 |
| --- | --- |
| 查看演示、浏览计算方法 | Windows 发布包和 Python 环境。14 项方法中，部分提供可运行的离线步骤，部分提供配方或指导 |
| 用自己的知识库与材料库 | 由数据所有者提供独立资料包，按[本地接入指南](docs/operations/private-release.md)绑定。公开包不含课题组私有数据 |
| 从 PDF 提取材料数据 | 单独安装 [SciCrucible v2.1.0](https://github.com/Xinyang-Li666/SciCrucible/releases/tag/v2.1.0)，按[导入与回查指南](docs/scicrucible.md)操作。实时查询另需验证 |
| 跨项目检索长期记忆 | 按环境配置 TiMem、PostgreSQL、Qdrant 和本地 BGE-M3，初始化索引并绑定项目。空白 Windows 环境的完整部署仍待联验 |
| 使用多个研究 Agent | 按[角色推荐指南](docs/operations/model-recommendations.md)读取宿主模型清单，确认配置后再验证真实调用。公开版已停用个人 Gemini 中继 |
| 运行真实计算 | 准备获授权的服务器、调度器、计算软件和匹配的模型文件。先核对执行环境和任务范围 |

<details>
<summary><strong>展开完整安装提示词 · 含 SciCrucible、跨项目记忆与分项验收</strong></summary>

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

</details>

## 版本与反馈

v0.2.0-beta.1 为 Windows 公开测试版。本轮检查覆盖离线方法、模型建议和前端构建，未重新联验真实集群或付费模型。MCP HTTP 暂不在试用支持范围。

欢迎在 [Issues](https://github.com/Xinyang-Li666/LLM-Materials-Workbench/issues) 提供版本、复现步骤、预期结果和脱敏回执。请勿附上密钥、私有模型、原始论文或未公开数据。

[MIT 许可证](LICENSE) · [第三方组件说明](THIRD_PARTY_NOTICES.md)
