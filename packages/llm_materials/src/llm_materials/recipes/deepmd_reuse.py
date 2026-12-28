"""Prepare independent DeePMD scratch-training inputs on a shared split."""
from copy import deepcopy
import math
from pathlib import PurePosixPath


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _names(values):
    return (isinstance(values, list) and bool(values)
            and all(isinstance(x, str) and x.strip() == x and x for x in values)
            and len(set(values)) == len(values))


def run(payload: dict) -> dict:
    """Expand a single-head training template. Group labels are user declarations."""
    _need(isinstance(payload, dict) and set(payload) == {"template", "seeds", "groups"},
          "需要 template、seeds、groups")
    template, seeds, groups = payload["template"], payload["seeds"], payload["groups"]
    _need(isinstance(seeds, list) and 1 <= len(seeds) <= 64
          and all(type(s) is int and 0 <= s < 2**32 for s in seeds)
          and len(set(seeds)) == len(seeds), "需要 1 至 64 个互异的非负 32 位整数种子")
    _need(isinstance(template, dict) and isinstance(groups, dict), "模板和来源分组应为对象")
    model, train = template.get("model"), template.get("training")
    _need(isinstance(model, dict) and _names(model.get("type_map"))
          and all(isinstance(model.get(k), dict) and model[k] for k in ("descriptor", "fitting_net"))
          and isinstance(train, dict), "需要含类型映射、描述符及拟合网络的单头训练模板")
    limits = [train[k] for k in ("num_epochs", "numb_steps") if k in train]
    _need(len(limits) == 1 and type(limits[0]) is int and limits[0] > 0,
          "训练步数与轮数必须且只能指定一个正整数")
    channels = train.get("training_data")
    validation = train.get("validation_data")
    if isinstance(channels, dict):
        channels = [channels]
    _need(isinstance(channels, list) and channels and all(isinstance(c, dict) for c in channels)
          and isinstance(validation, dict), "需要训练通道与独立验证集")
    if len(channels) > 1 or "prob" in channels[0]:
        probs = [c.get("prob") for c in channels]
        _need(all(type(p) in (int, float) and 0 < p <= 1 for p in probs)
              and abs(math.fsum(probs) - 1) <= 1e-12, "训练通道采样权重必须为正且和为 1")
    seen = set()
    source_groups = set()
    for channel in [*channels, validation]:
        systems = channel.get("systems")
        _need(_names(systems), "每个通道都需要非空且不重复的 systems 列表")
        for name in systems:
            path = PurePosixPath(name)
            _need(str(path) == name and name != "." and ".." not in path.parts
                  and "\\" not in name and name not in seen, "系统路径重复或不规范")
            seen.add(name)
            group = groups.get(name)
            _need(isinstance(group, str) and group and group == group.strip(), "来源分组不完整")
            if channel is validation:
                _need(group not in source_groups, "训练与验证存在同源分组")
            else:
                source_groups.add(group)
    _need(seen == set(groups), "来源分组含模板未使用的系统")
    members = []
    for seed in seeds:
        cfg = deepcopy(template)
        for block in (cfg["model"]["descriptor"], cfg["model"]["fitting_net"], cfg["training"]):
            block["seed"] = seed
        members.append({"seed": seed, "input": cfg})
    return {"members": members, "training_systems": len(seen) - len(validation["systems"]),
            "validation_systems": len(validation["systems"]),
            "notice": "仅按声明核对来源分组并派生输入草案。未读取数据、核验标签及类型顺序、执行 DeePMD 版本检查或训练。各成员应使用独立工作目录。"}
