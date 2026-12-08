"""Deterministic Chinese figure/method artifacts for the existing report system."""

import csv
import io
import json
from typing import Any, cast

from .models import AnalysisRecord

LOCAL_STRUCTURE_OUTPUT_FILES = (
    "analysis-record.json",
    "local-structure-result.json",
    "local-structure-statistics.csv",
    "local-structure-frames.json",
    "local-structure-distributions.svg",
    "local-structure-method.md",
)

LABELS = {
    "mean_normal_strain": "平均正应变",
    "equivalent_deviatoric_strain": "等效偏应变",
    "stress.mean_normal_GPa": "平均正应力 / GPa",
    "stress.von_mises_GPa": "von Mises 应力 / GPa",
}


def local_structure_figure(summary: dict[str, Any]) -> Any:
    import matplotlib as mpl
    from matplotlib.figure import Figure

    metrics = sorted({h["metric"] for h in summary["histograms"]})
    with mpl.rc_context({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"]}):
        figure = Figure(
            figsize=(10, max(3.4, 2.8 * ((len(metrics) + 1) // 2))), layout="constrained"
        )
        if not metrics:
            ax = figure.subplots()
            ax.text(0.5, 0.5, "没有可绘制的有效指标；请查阅缺口说明。", ha="center")
            ax.set_axis_off()
            return figure
        axes = figure.subplots((len(metrics) + 1) // 2, 2, squeeze=False).flat
        for metric, ax in zip(metrics, axes, strict=False):
            for h in summary["histograms"]:
                if h["metric"] != metric:
                    continue
                centers = [
                    (a + b) / 2 for a, b in zip(h["edges"][:-1], h["edges"][1:], strict=True)
                ]
                ax.plot(
                    centers,
                    h["probability"],
                    label="全体系" if h["element"] == "All" else h["element"],
                    linewidth=1.4,
                )
            view = "总体变化" if metric.startswith("total.") else "内部畸变"
            label = LABELS.get(metric, LABELS.get(metric.split(".")[-1], metric))
            ax.set_title(label if metric.startswith("stress.") else f"{view}：{label}")
            ax.set_xlabel(label if "GPa" in metric else f"{label} / 1")
            ax.set_ylabel("区间概率（选定帧等权）")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
        for ax in list(axes):
            ax.set_axis_off()
        figure.suptitle("图1 选定构型的局域应力与畸变分布", fontsize=12)
    return figure


def local_structure_output_texts(record: AnalysisRecord) -> dict[str, str]:
    import matplotlib as mpl

    summary = cast(dict[str, Any], record.statistics["local_structure"])
    data = io.StringIO(newline="")
    fields = (
        "frame",
        "step",
        "time_ps",
        "metric",
        "element",
        "count_valid",
        "count_invalid",
        "mean",
        "std",
        "median",
        "quantiles",
    )
    writer = csv.DictWriter(data, fieldnames=fields)
    writer.writeheader()
    for row in summary["spatial"]:
        writer.writerow({**row, "quantiles": json.dumps(row["quantiles"], ensure_ascii=False)})
    p = cast(dict[str, Any], record.parameters["local_structure_parameters"])
    figure = local_structure_figure(summary)
    stream = io.StringIO()
    with mpl.rc_context(
        {"svg.hashsalt": "llm-materials-local-structure-v1", "svg.fonttype": "none"}
    ):
        figure.savefig(stream, format="svg", metadata={"Date": None})
    text = (
        "# 局域应力与晶格畸变分析方法\n\n"
        "本文件是方法与图表附件，不替代项目持续更新的科学主报告。\n\n"
        f"参考构型：{p.get('reference_ref')}，帧 {p.get('reference_frame')}；"
        f"参考类型：{p.get('reference_kind')}。\n\n"
        f"应力贡献：{'仅维里' if p['stress_contribution'] == 'virial' else '总应力（含动能）'}；"
        "输出应力以拉伸为正，单位 GPa。原子体积采用声明的 Voronoi／输入体积，"
        "空位会改变邻域体积分配；已归一化应力不再次除体积。\n\n"
        f"所选帧：{p['frames']['indices']}；方案：{p['frames']['plan_ref']}；"
        f"选择理由：{p['frames']['reason']}。没有分析未选帧。\n\n"
        f"邻域：`{json.dumps(p.get('neighbors'), ensure_ascii=False)}`；"
        f"视角：{p.get('strain_views')}。total 保留整体晶胞变化，internal 扣除整体晶胞仿射变形，"
        "二者均不等同于 D_min²。\n\n"
        "平均正应变 = tr(E)/3，不是精确体积变化率；等效偏应变 = sqrt((2/3) E_dev:E_dev)。"
        "legacy_al_eps_eq = sqrt((3/2) E_dev:E_dev)，仅用于历史定义对照。"
        "张量顺序 xx, yy, zz, xy, xz, yz；剪切分量是张量量，不是工程剪切。\n\n"
        "同温度独立轨迹的热振动不会逐帧抵消。空间分布标准差与帧统计量的时间波动分别记录，"
        "不提供无依据的置信区间。\n\n"
        "## 图1说明\n\n"
        "图1比较选定帧内全体系及各元素的局域指标分布。横轴为相应指标，"
        "应力单位为 GPa，应变无量纲；纵轴是直方区间概率，先对各帧有效原子等权，"
        "再对选定帧等权，不表示独立重复或误差条。曲线用于定位分布变化，不能独自证明强化机制。\n\n"
        "## 已发现的缺口\n\n"
        + ("\n".join(f"- {s}" for s in summary["issues"]) or "无数据缺口记录。")
        + "\n\n实际机制解释应结合组成、参考条件与竞争解释，融入本项目主报告。\n"
    )
    return dict(
        zip(
            LOCAL_STRUCTURE_OUTPUT_FILES,
            [
                record.model_dump_json(indent=2),
                json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
                data.getvalue(),
                json.dumps(record.statistics["frames"], ensure_ascii=False, indent=2),
                stream.getvalue(),
                text,
            ],
            strict=True,
        )
    )
