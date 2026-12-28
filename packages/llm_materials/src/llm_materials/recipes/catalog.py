"""Method index and explicitly requested offline steps."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import sys
import unicodedata

from .offline import STEPS, evaluate, example


@dataclass(frozen=True)
class Method:
    id: str
    name: str
    software: str
    purpose: str
    status: str
    keywords: str
    inputs: str
    checks: str


# Workbench public columns only. Parity is checked by test_method_catalog.
_METHODS = (
    Method(
        "green-kubo-thermal_conductivity",
        "Green–Kubo 热导率",
        "LAMMPS",
        "由平衡热流的自相关积分计算热导率。",
        "已有方法卡",
        "GK 导热系数 热流",
        "平衡热流、采样间隔、温度、体积和独立重复。",
        "报告热导率与积分窗口敏感性。先确认模型的热流定义适用，避免用未收敛的相关积分排序。",
    ),
    Method(
        "green-kubo-shear_viscosity",
        "Green–Kubo 剪切黏度",
        "LAMMPS",
        "由剪切应力的自相关积分计算剪切黏度。",
        "已有方法卡",
        "GK 粘度 黏度",
        "平衡态非对角应力、体积、温度与采样间隔。",
        "报告剪切黏度及各分量、不同截断窗口的差异。先核对应力单位和相关积分平台。",
    ),
    Method(
        "atomic-self-diffusion-msd",
        "MSD 自扩散系数",
        "LAMMPS；Python / NumPy 后处理",
        "拟合指定原子组的均方位移随时间的斜率，得到自扩散系数。",
        "已有方法卡",
        "扩散 MSD",
        "原子组、连续展开的三维轨迹、真实采样时间及拟合区间。",
        "报告扩散系数与拟合窗口敏感性。核对跨周期位移和线性扩散区，二维体系不能直接套三维配方。",
    ),
    Method(
        "elastic-finite-strain-dp",
        "有限应变弹性常数",
        "LAMMPS / DeepMD 势",
        "对晶胞施加小应变，从应力响应求弹性常数。",
        "已有方法卡",
        "弹性 模量",
        "平衡晶胞、应变幅度、正负扰动与应力响应。",
        "报告弹性张量。核对应力符号、分量顺序和线性区间。",
    ),
    Method(
        "linear-thermal-expansion",
        "线热膨胀系数",
        "Python / NumPy / pandas",
        "从多个温度下的晶胞长度估算指定温区的线热膨胀系数。",
        "历史方法待审",
        "CTE 热胀",
        "同一晶胞各温点的平均体积，可同时提供完整三轴平均长度，详见 cte 示例。",
        "报告线膨胀系数与计算温区。注明方向，区分线膨胀与体膨胀，检查是否跨越相变。",
    ),
    Method(
        "local-stress-distortion",
        "局域应力与晶格畸变",
        "LLMMC Python 分析器",
        "对齐母相与缺陷结构，比较原子邻域的应力和晶格畸变。",
        "已有技术指导",
        "OVITO 局部应力 应变",
        "参考构型、原子对应、当前帧、邻域和应力约定。",
        "输出局域应变或应力统计。缺少应力时只做应变。需安装 local-structure 可选依赖。",
    ),
    Method(
        "deepmd-active-learning",
        "DeepMD 主动学习",
        "DeePMD-kit",
        "训练势模型，按模型分歧挑选需要补充标注的构型。",
        "已有技术指导",
        "势函数训练 DPA 势模型",
        "训练模板、随机种子列表及训练与验证系统的来源分组。",
        "汇总各成员误差、候选权重对比和待标注结构。普通权重与 EMA 分开，内部验证不能证明跨体系精度。",
    ),
    Method(
        "melting-curve-fit",
        "熔点曲线拟合",
        "Python / SciPy",
        "拟合温度扫描中的物性转变曲线，估计熔点及其对拟合温区的敏感性。",
        "历史方法待审",
        "熔点 拟合",
        "温度扫描物性、固液参考、拟合范围和选点规则。",
        "比较拟合中心随选点和温区的变化。转变中心不能单独证明平衡熔点。",
    ),
    Method(
        "melting-bidirectional-ti",
        "双向热力学积分估计熔点",
        "calphy / LAMMPS",
        "比较固液自由能，结合双向积分评估熔点及迟滞。",
        "历史方法待审",
        "TI 自由能",
        "固液参考态、压力、温度、双向积分路径与采样。",
        "比较固液自由能交点、正反向差异与不确定度。核对两相稳定性。",
    ),
    Method(
        "oxidation-carbon-tracking",
        "氧化轨迹碳链及产气追踪",
        "Python / NumPy / SciPy",
        "跟踪氧化轨迹中碳链的演化及后续产气事件。",
        "历史方法待审",
        "氧化 碳链 产气",
        "带稳定原子编号的轨迹、周期盒、成键阈值和采样间隔。",
        "输出碳链演变与产气事件。记录分母和封端定义，检查阈值及采样频率敏感性。",
    ),
    Method(
        "oxidation-thermodynamics",
        "开放数据氧化热力学计算",
        "Python / pycalphad",
        "根据反应物、产物和公开热力学数据比较氧化反应倾向。",
        "历史方法待审",
        "CALPHAD 氧化",
        "配平反应、物种相态、热力学数据版本、温度和分压。",
        "比较统一基准下的反应自由能。热力学倾向不能单独说明实际反应速率。",
    ),
    Method(
        "alcu-aging-hardness",
        "Al–Cu 时效硬度建模",
        "Python / scikit-learn（拟合脚本）",
        "用合金成分和时效条件估计硬度，按配方分组检验预测误差。",
        "同源可行性示例",
        "铝铜 铝合金 AlCu 时效",
        "成分、热处理、硬度标尺、来源分组和数据拆分。",
        "报告按配方或来源分组的预测误差。区分硬度标尺，同源结果不能替代外部验证。",
    ),
    Method(
        "oxyacetylene-ablation",
        "氧乙炔线烧蚀率预测",
        "训练软件待核实",
        "从陶瓷组成和烧蚀试验条件预测线烧蚀率。",
        "训练待核实",
        "烧蚀 氧乙炔",
        "组成、实验条件、线烧蚀率单位和独立来源分组。",
        "先核对可用样本与训练记录。线烧蚀率和质量烧蚀率分开，已有数据不表示已有模型。",
    ),
    Method(
        "phase-coexistence",
        "多相共存：两相熔点与三相共晶",
        "Python / LAMMPS",
        "计算固液两相的体积指标，核对两固一液的三相共存方案。",
        "离线准备 · 三相待实测",
        "两相共存 三相共存 共晶温度 熔点 固液界面",
        "两相提供温度、体积和固液参考；三相提供组成、温压与判据。",
        "初始分组不能代替相识别。不得仅凭共存初态或计划推断平衡温度。",
    ),
)
_GK = "llm_materials.recipes.transport.build_transport_recipe_cards"
_BUILDERS = {
    "green-kubo-thermal_conductivity": (_GK, 1),
    "green-kubo-shear_viscosity": (_GK, 1),
    "atomic-self-diffusion-msd": ("llm_materials.recipes.diffusion.build_diffusion_recipe_card", 1),
    "elastic-finite-strain-dp": ("llm_materials.recipes.elastic.build_elastic_recipe_card", 2),
}
_ANALYSIS = {
    "local-stress-distortion": "llm_materials.analysis.local_structure.analyze_local_structure_frame"
}


def _normalize(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _summary(method: Method) -> dict:
    if method.id in _BUILDERS:
        kind = "recipe"
    elif method.id in STEPS:
        kind = "offline"
    elif method.id in _ANALYSIS:
        kind = "analysis"
    else:
        kind = "guide"
    return dict(id=method.id, name=method.name, software=method.software, purpose=method.purpose,
                status=method.status, kind=kind)


def search(query: str = "") -> list[dict]:
    """Match all whitespace-separated terms, ignoring case and punctuation."""
    terms = [_normalize(t) for t in query.split() if _normalize(t)]
    if query.strip() and not terms:
        return []
    return [
        _summary(m) for m in _METHODS
        if all(term in _normalize(" ".join((m.id, m.name, m.software, m.purpose, m.keywords)))
               for term in terms)
    ]


def detail(method_id: str) -> dict:
    method = next((m for m in _METHODS if m.id == method_id), None)
    if method is None:
        raise KeyError(method_id)
    result = asdict(method) | _summary(method)
    if method.id in _BUILDERS:
        builder, version = _BUILDERS[method.id]
        result.update(entry=builder, recipe_version=version)
        if builder == _GK:
            result["property_kind"] = method.id.removeprefix("green-kubo-")
    elif method.id in STEPS:
        module, examples = STEPS[method.id]
        if method.id in {"linear-thermal-expansion", "deepmd-active-learning"}:
            result["package"] = dict(
                stage="llm_materials.recipes.method_package.stage",
                collected="llm_materials.recipes.method_package.collected",
                guide="docs/operations/computation-methods.md",
                note="准备新包与回收核对。提交沿用原执行器，结果待科研验收。",
            )
        result.update(entry=f"llm_materials.recipes.{module}.run", examples=list(examples),
                      command=f"llm-materials methods --run {method.id} --input input.json")
    else:
        result["entry"] = _ANALYSIS.get(method.id)
    return result


def arguments(parser: argparse.ArgumentParser) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", help="只执行指定方法的离线步骤")
    mode.add_argument("--example", help="按示例名输出合成 JSON")
    parser.add_argument("--input", help="与 --run 配套的本地 JSON 文件")
    mode.add_argument("--query", help="按名称、软件或关键词搜索")
    mode.add_argument("--show", help="按完整方法 ID 查看输入和核对要点")


def run(args: argparse.Namespace) -> int:
    response = dict(source="harness/webapp/ui/src/calculation-methods.json", read_only=True,
                    notice="方法目录不含项目实例、权重或执行授权。配方入口仅构建方法卡。")
    if (args.run is None) != (args.input is None):
        print(json.dumps(dict(error="RUN_AND_INPUT_REQUIRED")))
        return 2
    if args.run is not None or args.example is not None:
        try:
            response = example(args.example) if args.example is not None else evaluate(args.run, args.input)
        except (ValueError, TypeError, KeyError, OSError, ArithmeticError, RecursionError) as exc:
            reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            print(json.dumps(dict(error="INVALID_METHOD_INPUT", reason=reason)))
            return 2
    elif args.show is not None:
        try:
            response["method"] = detail(args.show)
        except KeyError:
            print(json.dumps(dict(error="METHOD_NOT_FOUND")))
            return 2
    else:
        response["methods"] = search(args.query or "")
    # Redirected Windows consoles can use a local code page. Keep JSON portable.
    text = json.dumps(response, ensure_ascii=False)
    if not sys.stdout.isatty() and hasattr(sys.stdout, "buffer"):
        sys.stdout.buffer.write((text + "\n").encode("utf-8"))
    else:
        print(text)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线计算方法目录")
    arguments(parser)
    raise SystemExit(run(parser.parse_args()))
