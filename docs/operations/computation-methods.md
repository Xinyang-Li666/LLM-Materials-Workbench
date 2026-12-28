# 从科研计算 Agent 查询已有计算方法

可以直接对 Agent 说“先找已有的自扩散方法，告诉我需要哪些轨迹和单位，暂时不要计算”。本机安装 llm-materials 后，在任意目录执行以下命令即可，无需工作台、数据库、服务器连接或项目初始化。

~~~powershell
llm-materials methods
llm-materials methods --query "LAMMPS 热导率"
llm-materials methods --show green-kubo-thermal_conductivity
python -m llm_materials.recipes.catalog --query MSD
~~~

查询按方法名、软件、ID 和关键词匹配，多个词须同时命中。空结果与错误 ID 分开处理，前者返回空列表，后者返回 METHOD_NOT_FOUND 和退出码 2。使用 --show 查看输入、输出核对要点和接口。命令始终只读。

## 看懂返回内容

| kind | 方法 | 如何使用 |
| --- | --- | --- |
| recipe | Green–Kubo 热导率、剪切黏度，MSD 自扩散，有限应变弹性 | entry 指向现有方法卡构建函数。使用项目审核后的参数生成版本化卡片。两个 Green–Kubo 方法使用同一构建函数，按 property_kind 选择 TransportParameters.properties。生成卡片不会提交任务。 |
| analysis | 局域应力与晶格畸变 | 使用已有分析器，需安装 local-structure 可选依赖并核实参考结构和帧。 |
| offline | 线热膨胀、多相共存、DeepMD 训练准备 | 可调用已有离线步骤。 |
| guide | 熔点曲线拟合、双向热力学积分、氧化碳链与产气、开放数据氧化热力学、Al–Cu 时效硬度、氧乙炔线烧蚀率 | 作为选择方法与准备输入的指导。entry 为空，须从项目核对已批准实例或已有脚本。待审、示例和未核实的限制保留。 |

status 沿用工作台的方法状态。项目批准的计算实例只证明该实例在原条件下的审核结果。复用时先核对原项目的条件、输入、方法版本和回执，适配新项目后再按原授权流程执行。补充或发布计算实例仍需人工审核。

## 直接运行已经提取的离线步骤

在 Windows PowerShell 中使用下方示例。先在空白目录试用，输入文件只放合成数据。现有文件请换名。安装版的命令位于安装目录的 venv\Scripts 下。以下命令也可用 python -m llm_materials.recipes.catalog 代替 llm-materials methods。

~~~powershell
llm-materials methods --show linear-thermal-expansion
llm-materials methods --example cte | Set-Content -Encoding UTF8 cte.json
llm-materials methods --run linear-thermal-expansion --input cte.json

llm-materials methods --example two-phase | Set-Content -Encoding UTF8 two.json
llm-materials methods --run phase-coexistence --input two.json
llm-materials methods --example three-phase | Set-Content -Encoding UTF8 three.json
llm-materials methods --run phase-coexistence --input three.json

llm-materials methods --example deepmd | Set-Content -Encoding UTF8 train.json
llm-materials methods --run deepmd-active-learning --input train.json
~~~

每次执行只读指定的本地 JSON，结果输出到终端。input_sha256 标识输入文件原始字节，method_version 标识离线步骤版本。submitted 为 false。需要存档时由调用方保留输入、结果和软件版本。任何训练、模拟、调度提交和正式实例入库都不在此命令内。

| 示例 | 可以得到什么 | 使用前核对 |
| --- | --- | --- |
| cte | 各点必填严格递增的 T_K 和平均晶胞体积 mean_V_A3，以体积立方根作为有效长度。另给完整 a、b、c 三轴平均长度时同时计算各轴结果，单位 10⁻⁶ K⁻¹ | 体积对应同一晶胞。沿一个晶轴的结果不能当成三个方向的平均值。核对温区、相变和长度定义。 |
| two-phase | 同组成、同压力，固液参考各四个不同温度，按 [K, Å³/原子] 输入。按历史曲线计算体积相对指标，保留原值与截断值 | 原始值越界时检查参考区间。该指标不能单独确定熔点或证明真实液相比例。 |
| three-phase | 核对两个固相和一个液相的方案信息 | 只检查输入，未从历史原件复现三相计算，不能给出共晶温度。 |
| deepmd | 按单头训练模板 template、互异随机种子 seeds、来源组映射 groups 派生多成员输入 | 需要核对数据源和分组，实际文件、训练环境和训练后精度另行验证。仅覆盖主动学习中的训练准备。 |

## 同步与更新

目录以工作台 harness/webapp/ui/src/calculation-methods.json 为依据，仅同步名称、软件、用途和方法状态，另附可复用的输入与核对说明。保留稳定 ID，不复制项目记录、路径、授权、私有权重或历史输入。方法目录随核心包版本更新，离线查询不会重新读取工作台。调整方法时同步修改 llm_materials/recipes/catalog.py 和工作台目录，运行 tests/unit/recipes/test_method_catalog.py 核对两端。新增实例沿用工作台原登记，不要按配方或温度另建同名方法。

## 从输入准备到回收分析

适用于**新准备**的线热膨胀或 DeepMD 单头训练任务。计算 Agent 调用 Python 接口即可，不另开控制器。旧包没有 method-analysis.json 时只做原日志离线回放，禁止修改冻结输入补文件。

### 准备

按 [通用项目执行包](prepared-execution-package.md) 取得实际任务、资源、策略、站点与启动脚本。先在新准备目录操作。tasks 是同一项目的 ExecutionTask 列表，按任务分别指定 work_path、原输入 forward_files、回收列表 backward_files、必需结果 expected_outputs。files 的键为任务 ID，值为从原输入文件名到原始 bytes 的字典。不要把本机目录、权重或配置放进公开示例。

~~~python
from llm_materials.recipes.method_package import stage, collected, CTE, DP
from llm_materials.workflow.prepared_package import prepared_package_hash

options = dict(temperatures_K=[300, 400], start_exclusive=25000,
               end_inclusive=50000, stride=100)
draft = stage(CTE, tasks, resources, strategy, workspace, files, options)
# 依照实际环境补齐已有执行包要求的环境及绑定字段后再计算计划摘要
digest = prepared_package_hash(draft)
~~~

- CTE 每个任务对应同一构型的一组目标温度。示例用 300 和 400 K，须在两份回收列表声明 cte_300.log、cte_400.log。实际温点和采样区间取自课题。按 LAMMPS metal 单位，单段表头需含 Step Temp Volume Lx Ly Lz Xy Xz Yz。检查目标温度、真实均温、原子数、结束标记、平衡性与相变。采样窗左开右闭。结束标记缺失时仅作诊断，不能单凭有数值认定任务合格。
- DeepMD 改用 stage(DP, tasks, resources, strategy, workspace, files, dict(training=payload, model_file="model.ckpt-100.pt"))。payload 为 deepmd 示例同结构的实际参数。每个种子对应一个任务，按 seeds 顺序生成独立 input.json，启动脚本须确实读取此文件。适用 PyTorch 单段、明确 numb_steps 的训练。100 只是示例。声明 lcurve.out、train.stderr.log 和实际末步 model.ckpt-步数.pt 或 model.ckpt 为必需输出；有独立验证时把 val.log 也列为必需。不得把链接当成已回收的模型实体。
- 包装器自动添加 method-analysis.json 和训练所需的 input.json。两者不要预先放入 forward_files。它不生成站点脚本，不代替环境核验或批准。先核对任务命令、训练集、模型类型、元素顺序、资源和目录隔离。若正式入口要求环境证明且该训练环境尚未支持，停止在准备阶段，不能借用别的环境回执。

### 提交和监控

使用原项目正式设计、计划、启动和清单批准流程。只在批准后由已有执行器提交，读取同一台账。提交结果不明先对账。调度完成后通过原执行器 collect_outputs=True 回收，保留清单与 execution_collection 工件版本。合成测试不构成批准或真实服务器联验。

### 只读核对

~~~python
review = collected(state_dir, workspace, project=project_id,
                   submission_version=version, submission_hash=approved_hash,
                   collection_version=receipt_version, task_id=task_id)
~~~

state_dir 为原项目状态目录，workspace 为准备时实际执行工作根，approved_hash 取自批准的提交清单，不能填计划摘要。一次读取一个任务。核对清单、尝试号、输入字节、归档完成标识、必需输出及摘要，诊断归档不可用于正式结果。输出保留来源和分析结果。模型文件只在本地流式计算摘要，不加载权重。日志核查不能证明模型可用，需分别看最终训练与独立验证步数和误差，再按课题验收。scientific_acceptance 固定为 false，分析接口无权写验收。

旧日志可直接向 llm_materials.recipes.cte_collection.analyze 传入日志名到 bytes 的映射和采样参数；训练日志用 deepmd_collection.analyze，参数为 expected_steps 及可选的 model_sha256。直接读日志不验证归档身份。
