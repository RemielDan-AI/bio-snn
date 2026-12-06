"""汇总所有数据集的标签，生成统一的标签表（供混合预训练使用）。

来源：
  ESC-50        50 类（单标签，每类 40）
  UrbanSound8K  10 类（映射到 ESC 的 3 类 + 7 个独立类）
  FSD50K        200 个 AudioSet 标签（映射到 ESC 名 + 未映射的独立标签）

输出：
  runs/labels.json          机器可读：canonical / aliases / counts / source
  docs/LABELS.md            人读：三张表 + 统一词表

用法：python dev/build_labels.py
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT.parent / "audio-cnn"
ESC = AUDIO / "data" / "ESC-50-master"
US8K = ROOT / "data" / "us8k_wav"

# ESC-50 中文名（按官方 50 类）
ZH = {
    "airplane": "飞机", "breathing": "呼吸", "brushing_teeth": "刷牙", "can_opening": "开罐",
    "car_horn": "汽车喇叭", "cat": "猫", "chainsaw": "电锯", "chirping_birds": "鸟鸣",
    "church_bells": "教堂钟声", "clapping": "鼓掌", "clock_alarm": "闹钟", "clock_tick": "钟表滴答",
    "coughing": "咳嗽", "cow": "牛", "crackling_fire": "柴火噼啪", "crickets": "蟋蟀", "crow": "乌鸦",
    "crying_baby": "婴儿哭声", "dog": "狗", "door_wood_creaks": "木门吱呀",
    "door_wood_knock": "敲门", "drinking_sipping": "喝水", "engine": "引擎",
    "fireworks": "烟花", "footsteps": "脚步", "frog": "青蛙", "glass_breaking": "玻璃破碎",
    "hand_saw": "手锯", "helicopter": "直升机", "hen": "母鸡", "insects": "昆虫",
    "keyboard_typing": "打字", "laughing": "笑声", "mouse_click": "鼠标点击", "pig": "猪",
    "pouring_water": "倒水", "rain": "雨声", "rooster": "公鸡", "sea_waves": "海浪",
    "sheep": "羊", "siren": "警笛", "sneezing": "打喷嚏", "snoring": "打鼾", "thunderstorm": "雷雨",
    "toilet_flush": "冲马桶", "train": "火车", "vacuum_cleaner": "吸尘器",
    "washing_machine": "洗衣机", "water_drops": "水滴", "wind": "风声",
}
US8K_ZH = {
    "air_conditioner": "空调", "car_horn": "汽车喇叭", "children_playing": "儿童玩耍",
    "dog_bark": "狗吠", "drilling": "钻孔", "engine_idling": "引擎怠速",
    "gun_shot": "枪声", "jackhammer": "破碎锤", "siren": "警笛", "street_music": "街头音乐",
}
US8K2ESC = {"dog_bark": "dog", "siren": "siren", "car_horn": "car_horn"}


def esc_labels() -> tuple[list[str], Counter]:
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    counts = Counter(r["category"] for r in rows)
    return sorted(counts), counts


def us8k_labels() -> Counter:
    man = US8K / "labels.jsonl"
    rows = [json.loads(l) for l in man.read_text(encoding="utf-8").splitlines() if l.strip()]
    return Counter(r["label"] for r in rows)


def fsd_labels() -> Counter:
    cache = ROOT / "runs" / "fsd50k_counts.json"
    if cache.exists():
        return Counter(json.loads(cache.read_text(encoding="utf-8"))["counts"])
    return Counter()


def main() -> None:
    esc, esc_counts = esc_labels()
    us = us8k_labels()
    fsd = fsd_labels()

    vocab = {}
    for c in esc:
        vocab[c] = {"zh": ZH.get(c, c), "source": "esc50", "count": esc_counts[c],
                    "aliases": [c]}
    for c, n in us.items():
        canon = US8K2ESC.get(c, c)
        if canon in vocab:
            vocab[canon]["count"] += n
            vocab[canon]["aliases"].append(f"us8k:{c}")
            vocab[canon]["source"] = "esc50+us8k"
        else:
            vocab[c] = {"zh": US8K_ZH.get(c, c), "source": "us8k", "count": n, "aliases": [c]}

    docs = f"""# 全部标签表

三个数据集的标签总量：**ESC-50 {len(esc)} 类** + **UrbanSound8K {len(us)} 类** +
**FSD50K {len(fsd)} 个 AudioSet 标签**。下面是可直接拿去当输出词表的统一列表。

## 一、ESC-50（50 类，每类 40 条）

| # | 标签 | 中文 | 条数 |
|---|---|---|---|
"""
    for i, c in enumerate(esc, 1):
        docs += f"| {i} | `{c}` | {ZH.get(c, c)} | {esc_counts[c]} |\n"

    docs += f"""
## 二、UrbanSound8K（10 类，8732 条）

| # | 标签 | 中文 | 条数 | 并入 ESC 的 |
|---|---|---|---|---|
"""
    for i, (c, n) in enumerate(sorted(us.items()), 1):
        canon = US8K2ESC.get(c)
        docs += f"| {i} | `{c}` | {US8K_ZH.get(c, c)} | {n} | {('`' + canon + '`') if canon else '—'} |\n"

    PARENT = {"Animal", "Domestic_sounds_and_home_sounds", "Human_voice", "Music",
              "Musical_instrument", "Vehicle", "Mechanisms", "Tools", "Liquid", "Water",
              "Glass", "Wood", "Hands", "Wind", "Fire", "Explosion", "Alarm", "Bell",
              "Percussion", "Speech", "Singing", "Male_voice", "Female_voice", "Crowd",
              "Domestic_animals_and_pets", "Wild_animals", "Bird", "Crow",
              "Crying_and_sobbing", "Laughter", "Breathing", "Respiratory_sounds",
              "Human_group_actions", "Sound_effects", "Synthesizer", "Ambient_noise",
              "Background_noise", "Noise", "Fart", "Burping_and_eructation"}
    docs += f"""
## 三、FSD50K（{len(fsd)} 个 AudioSet 标签，按条数排序）

★ = 上位类（`Animal` / `Human_voice` 这种），建议**不要**放进输出词表。

| # | 标签 | 条数 | 上位类 |
|---|---|---|---|
"""
    for i, (c, n) in enumerate(fsd.most_common(), 1):
        docs += f"| {i} | `{c}` | {n} | {'★' if c in PARENT else ''} |\n"

    docs += f"""
完整机器可读版见 `runs/labels.json` 的 `fsd_all`。

## 四、发给混合预训练用的词表

混合预训练要能输出**所有**可能出现的标签，否则没见过的类永远报不出来。建议：

| 层级 | 词表 | 大小 | 用途 |
|---|---|---|---|
| 核心 | ESC-50 的 50 类 | 50 | 单样本微调 + 混合测试都在这个集合内 |
| 扩展 | 50 + US8K 独有的 7 类 | 57 | 想覆盖城市声音时用 |
| 全量 | 57 + FSD50K 未映射的叶子标签 | 57 + N | 需要更细的事件区分时用 |

FSD50K 的 200 个标签里有相当一部分是上位类（`Animal`、`Human_voice`、`Music`…），
建议用 `[`runs/labels.json`](runs/labels.json)` 里的 `fsd_unmapped` 列表挑**叶子标签**再加进词表。
"""

    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "LABELS.md").write_text(docs, encoding="utf-8")

    fsd_mapped = [c for c in fsd if c in set()]
    (ROOT / "runs" / "labels.json").write_text(json.dumps({
        "esc50": esc,
        "us8k": sorted(us),
        "us8k_to_esc": US8K2ESC,
        "vocab": vocab,
        "fsd_all": dict(sorted(fsd.items(), key=lambda kv: -kv[1])),
        "n_esc": len(esc), "n_us8k": len(us), "n_fsd": len(fsd),
        "n_core": len(esc), "n_extended": len(vocab),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"ESC-50 {len(esc)} 类，US8K {len(us)} 类，FSD50K {len(fsd)} 标签")
    print(f"统一词表（ESC + US8K 独有）共 {len(vocab)} 个")
    print("→ docs/LABELS.md, runs/labels.json")


if __name__ == "__main__":
    main()
