# 接入 SciCrucible 资料

本指南适用于 Windows 工作台 0.1.0 和 [SciCrucible v2.1.0](https://github.com/Xinyang-Li666/SciCrucible/releases/tag/v2.1.0)。

1. 在 SciCrucible 中使用自己的 PDF 完成提取和复核，再导出完整的材料数据集。也可先用其合成示例试用。
2. 在工作台已登记的项目下，由 Agent 使用正式导入脚本。按顺序执行 `scan`、`progress` 和 `publish`，使用同一个项目和导入任务 ID。字段选择及字段映射以已确定的样表为准。
3. 如要打开 PDF 原页，`scan` 指向包含 PDF 及解析文本的来源目录。发布时携带该批次的证据清单 `--source-evidence`。工作台会核对已绑定目录、记录出处及 PDF 文件摘要。
4. 切到工作台的材料库，选择导入的数据集，点击记录的「查看来源」。若证据绑定成功，详情会显示引文和 PDF 原页链接。

正式入口在安装目录的 `app/scripts/dev/material_dataset_intake.py`。用安装目录的 `venv/Scripts/python.exe` 运行。参数形式如下：

~~~powershell
$intake = '<安装目录>/app/scripts/dev/material_dataset_intake.py'
$python = '<安装目录>/venv/Scripts/python.exe'
$common = @('--registry','<本地项目登记 JSON>','--project','<项目 ID>','--task','<导入任务 ID>')
& $python -B $intake @common scan --pdf-dir '<证据所指的 PDF 与解析文本目录>' --name '<数据集显示名称>'
& $python -B $intake @common progress --phase extract --receipt '<批次处理回执 JSON>'
& $python -B $intake @common publish --export '<SciCrucible 完整导出目录>' --fields temperature '<性质字段 ID>' --field-map '<已确认字段映射 JSON>' --source-evidence '<对应的证据清单 JSON>'
~~~

处理回执提供已处理的 PDF SHA-256 列表 `processed_pdf_hashes`、`record_count` 与 `needs_review_count`。自定义性质字段的映射为包含 `id`、`label`、`key`、`unit` 和 `basis` 的 JSON 对象列表。无需原页跳转时可省略 `--source-evidence`。
