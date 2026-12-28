# 课题组私有数据的本地只读接入

本模块沿用工作台的材料表和知识目录接口。公开安装无需私有数据。只在授权成员自己的本机接入。当前不自动下载、不向远程推送，也不把条目导入个人记忆。工作台从正式登记读取已接入的版本。

## 发布准备

在独立私有仓库为每版建立不可变目录。不要原地覆盖已接入的版本。目录可放在开发仓库之外，也可放在已忽略的 private-data 下。公开安装包必须沿用文件白名单。

- 每套材料数据在 databases/<id>/ 下放 material-source.json 及 records.json。沿用三套数据包的格式。ID 为 thermal-conductivity、alcu-aging-hardness、ablation-experiments。
- knowledge/ 下放 knowledge-catalog.template.json 及其引用的 Wiki、文献索引。RSI 经验只有经审核并允许共享后才作为 Wiki 条目。计算卡和工具仍由原管理入口维护。
- 根目录 release.json 为 UTF-8 JSON。仅含 version（小写版本标识）、status（已批准版本为 approved）、files（相对路径到文件字节 SHA-256 的映射，不含清单自身）。只列上述实际被引用文件。候选、原文、个人对话、模型权重、查表数据、凭证及运行环境不得进入仓库。
- 管理员审核共享范围后，另行传递可信的清单文件 SHA-256。摘要只能检查内容一致性，不能独立证明授权。不得自行把候选标为批准。

## 安装与恢复

在已配置 Python 环境的工作台根目录，使用实际的私有快照绝对目录、独立登记表、项目 ID、所有权版本及可信摘要。示例变量需要由本机部署方指定。

~~~powershell
$opts=@($releaseDir,'--sha256',$trustedDigest,'--registry',$registry,'--project',$project,'--ownership',$ownership)
python -B -m harness.services.private_release @opts
~~~

默认只读。确认目标项目允许使用整套共享资料后追加 --apply。首次挂载只支持已有、未登记知识库和材料源的独立只读项目。不会覆盖旧的手工绑定或合并其他项目的同名数据集。不要直接对当前生产登记表试挂。所有有该项目读取权限的用户必须有权查看该包，禁止共享本机访问令牌。

更新时先带 --expected 及当前版本摘要预检，再加 --apply。按登记表修订号检查并原子更新。回退时传旧快照路径与旧版可信摘要，--expected 仍给当前摘要。登记后重读工作台，核对 Wiki、来源、记录数与版本。失败时检查旧快照是否可读，禁止手改登记绕过。此命令不迁移原始数据库，不替代 SciCrucible 的科研数据质量复核。

## 工作台启动时自动接入

本机管理员先准备一份独立登记表，保留一个已建立、可验证身份、显式声明 access_mode 为 read_only 的空来源项目。配置文件与登记表均由本机管理员控制，放在同步仓库外。不要从待验仓库读取可信摘要或启动配置。未指定启动参数时沿用原流程。

以下为本机配置示例。将所有示例值换成真实值，sha256 取自独立核准渠道，必须是 release.json 文件的 64 位小写 SHA-256。首次接入时 expected 必须为 null。

~~~json
{
  "registry": "D:\\LabLocal\\registry.json",
  "project": "lab-library",
  "ownership": 1,
  "root": "D:\\LabData\\releases\\v1",
  "sha256": "<管理员独立提供的目标摘要>",
  "expected": null
}
~~~

~~~powershell
$env:MATERIALS_FORMAL_READ_REGISTRY = 'D:\LabLocal\registry.json'
python -B -m harness.webapp.serve --private-pin 'D:\LabLocal\trusted.json'
~~~

启动时核验本地文件并同步登记。重复启动核实来源一致后不再写入。升级与回退均需更新 root、sha256，并将 expected 设为当前登记的完整摘要。旧目录要保留，不能原地替换。摘要不匹配、来源冲突、文件损坏或尚未获准会中止这次启动。核验和登记先于浏览器服务启动，后续端口或配对失败时需先检查登记版本再重试。默认工作台登记表不接受此自动写入。此入口不执行 git pull，不使用远程令牌，不把候选资料转为已批准。

## RSI 科研经验

沿用知识库的 methods 分类。负责人只把可迁移的做法改写成短文，保留反例、适用边界和原始复盘位置。计算卡、项目结果和个人记忆维持各自的登记方式。先在本地展示审核稿，再将获准共享的正文与清单一起冻结到新的获批版本。项目内批准、卡片采纳及检索命中均不代替共享审核。经验稿与旧版本都不能原地改写。撤回时换到不含该条目的新版本，已分发旧副本需另行处置。

目录为 knowledge/wiki/科研经验/methods/rsi-<短名>.md。模板使用 topic_id 为 rsi-experience，id 为去扩展名的文件名。正文不超过 4000 字符，以一级标题起始，顺序使用二级标题“适用条件”“建议做法”“反例与限制”“来源”。每节均须有内容。来源包含脱敏复盘名、章节或行号，另起一行写 SHA256 和一个空格及原件的 64 位小写摘要。条目本身的字节摘要另存于目录。不可加入个人对话、凭证、绝对路径、未授权原件或可还原的模型资产。

检索入口为 python -B -m harness.services.knowledge.private_experience --project <来源项目> --query <关键词>。来源项目必须具有项目读取、scicrucible:read 与相应目录和文件权限。仅挂载文件不会授予这些权限。每次复核当前绑定与内容摘要。按中文相邻双字或英文词匹配，标题加权，默认最多五条。结果只表示词面相关，科学适用性仍要回查。原件摘要用于本地对照，不保证接收方拥有原件。

### 单独安装科研经验增量包

使用本机独立配置 .runtime/experience-pin.json，保存在私有仓库外。字段 project、ownership、state_root 取自同一已有 Wiki 来源的项目 ID、所有权版本和状态根，root 指向包含 release.json 的本机版本绝对目录，sha256 使用独立核准的清单摘要。不要从下载包复制配置。仅适用于已有 Wiki 读取权限且未挂全量私有快照的项目。每个工作台只选择一处来源，不增加研究项目。

启动新版工作台后，在知识库全部项目的 Wiki 中查看科研经验。运行 python -B -m harness.services.knowledge.private_experience --shared --query "链端反应概率的分母" 验证。换版先保存原配置，更新目录和可信摘要后复查。回退只恢复旧配置；首次挂载可移走该配置停用增量。不要覆盖历史目录。未挂载的资料不得由 Agent 自行另找路径读取。
