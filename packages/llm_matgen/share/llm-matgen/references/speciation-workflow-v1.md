# 水相物种选择

先记录温度、pH、元素或配体总浓度、投料盐、背景盐及其单位。配比只能约束组分总量。缺失条件应标为假设并分别扫描。溶液中质子化态、配位数和形式电荷会影响后续模板选择。

用 `python -m llm_matgen aqueous speciate --input 请求.json --output 分布.json` 运行。输出文件应使用新路径。每份请求可传单个 pH 或等间距/不等间距的 pH 数组。Q1 目录给出可重放的两类请求。

- `components` 用组分名称作键，每项含 `total_M`（mol/L）及游离基准离子的 `charge`。游离基准物种自动计入。
- `species` 列出名称、相对于基准组分的 `stoich`、氢离子计量 `H`、电荷和 `logK_terms`。形成式以游离组分及 H⁺ 作反应物；水的活度取一，释放质子时 H 取负值。多个基础常数可按系数组合，酸解离反向使用时符号反向。
- `constants` 提供每个基础反应的 log₁₀K、出处、温度、离子强度和核对状态。任何 pending 会使结果标为 preliminary。各常数一次只改变一个，两个方向各 0.3，对所有引用该常数的反应同时生效。
- `temperature_K` 为绝对温度，`activity_model` 可选 ideal 或 davies。选择 davies 时提供对应温度的 `davies_A`；本版用浓度近似质量摩尔浓度，水密度取约 1 kg/L。高盐体系另有浓标误差。Davies 仅接受 I=0 的常数；用标准常数关闭修正即为理想溶液近似。
- `background` 指定旁观离子的电荷和浓度（M）。H⁺ 活度由 pH 固定，OH⁻ 需用输入的 Kw 定义。未结合的配体、成核物种和旁观离子都计入离子强度。若 `balance_with_monovalent_titrant` 为 true，按净电荷加入等量相反的一价滴定剂旁观离子；使用时须说明来源假设。
- 输出各物种 mol/L、各组分在该物种中的百分比、多核计量加权后的质量守恒残差（mol/L）、离子强度及每个扰动的前三名。前三按组分占比降序比较。超出约 0.5 M 的 Davies 外推只作定性提示。
- 排名只支持选择待建的物种。显式水数、配位方式和缺失物种的影响另行记录，待用户确认再进入模板建模。

Davies 公式和水中系数的参考见 [USGS 方法报告式 (5)](https://pubs.usgs.gov/wri/1999/4259/report.pdf) 和 [SKB TR-10-67 式 3-11 邻近讨论](https://skb.se/upload/publications/pdf/TR-10-67.pdf)。访问日期 2026-11-23。
