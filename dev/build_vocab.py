"""构建最终输出词表：FSD 只取细化（叶子）标签，音乐类全部合并成 music。

规则：
  1. ESC-50 的 50 类全部保留（核心）
  2. US8K 独有的 8 类加入
  3. FSD50K：音乐相关标签（Music/Musical_instrument/Guitar/Piano/Drum/...）统一合并为 `music`
  4. FSD50K：上位类（Animal/Human_voice/Vehicle/Mechanisms/...）丢弃，不单独成类
  5. FSD50K：其余细化标签保留；能映射到 ESC 名的并入 ESC 类（Dog→dog、Rain→rain…）

输出：
  runs/vocab.json   最终词表 + FSD 原始标签到 canonical 的映射 + 各来源计数
  docs/VOCAB.md     人读版

用法：python dev/build_vocab.py
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT.parent / "audio-cnn"
ESC = AUDIO / "data" / "ESC-50-master"
US8K = ROOT / "data" / "us8k_wav"

US8K2ESC = {"dog_bark": "dog", "siren": "siren", "car_horn": "car_horn"}

# FSD 标签 → ESC 类名（语义明确的映射）
FSD2ESC = {
    "Dog": "dog", "Bark": "dog",
    "Rain": "rain", "Raindrop": "rain", "Rain_on_surface": "rain",
    "Waves_and_surf": "sea_waves", "Ocean": "sea_waves",
    "Crying_and_sobbing": "crying_baby",
    "Clock": "clock_tick", "Tick": "clock_tick", "Tick-tock": "clock_tick",
    "Sneeze": "sneezing", "Cough": "coughing",
    "Chicken_and_rooster": "rooster", "Crow": "crow",
    "Crackle": "crackling_fire", "Fire": "crackling_fire",
    "Chirp_and_tweet": "chirping_birds",
    "Bird_vocalization_and_bird_call_and_bird_song": "chirping_birds",
    "Thunder": "thunderstorm", "Thunderstorm": "thunderstorm",
    "Siren": "siren", "Car_horn_and_car_alarm": "car_horn",
    "Vehicle_horn_and_car_horn_and_honking": "car_horn",
    "Cat": "cat", "Meow": "cat",
    "Laughter": "laughing", "Snoring": "snoring",
    "Clapping": "clapping", "Clap": "clapping",
    "Church_bell": "church_bells", "Bell": "church_bells",
    "Wind": "wind", "Water": "water_drops", "Pouring_water": "pouring_water",
    "Footsteps": "footsteps", "Run": "footsteps", "Walk_and_footsteps": "footsteps",
    "Helicopter": "helicopter", "Aircraft": "airplane",
    "Train": "train", "Rail_transport": "train",
    "Motorcycle": "engine", "Engine": "engine", "Idling": "engine",
    "Vacuum_cleaner": "vacuum_cleaner",
    "Frog": "frog", "Cricket": "crickets", "Insect": "insects",
    "Sheep": "sheep", "Cow": "cow", "Pig": "pig",
    "Boiling": "pouring_water", "Sizzle": "crackling_fire",
    "Tools": None, "Drill": "hand_saw", "Sawing": "hand_saw",
    "Keyboard_(musical)": "music", "Typing": "keyboard_typing",
    "Mouse": "mouse_click", "Click": "mouse_click",
}

# 音乐相关：全部合并为 music
MUSIC_PAT = re.compile(
    r"(music|instrument|guitar|piano|drum|percussion|synthesizer|orchestra|"
    r"string_section|brass|woodwind|banjo|ukulele|harmonica|harp|trumpet|"
    r"saxophone|flute|violin|cello|organ|choir|a_cappella|chant|mantra|"
    r"electronic|techno|dubstep|hip_hop|rock|pop_music|metal|punk|jazz|"
    r"classical|soul|reggae|country|funk|disco|blues|folk|yodeling|beatbox)",
    re.IGNORECASE,
)

# 名字里不含 music/instrument 但实际是乐器的，也并入 music
MUSIC_EXTRA = {
    "Cymbal", "Hi-hat", "Snare_drum", "Bass_drum", "Drum_kit", "Tambourine",
    "Maracas", "Singing", "Male_singing", "Female_singing", "Child_singing",
    "Choir", "A_cappella", "Chant", "Mantra", "Humming", "Yodeling",
    "Beatboxing", "Rapping", "Whistling", "Glockenspiel", "Marimba",
    "Xylophone", "Accordion", "Bagpipes",
}
# 语音类合并成一个 speech 类（不进 music，也不丢）
SPEECH_LABELS = {
    "Speech", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
    "Child_speech_and_kid_speaking", "Conversation", "Narration", "Monologue",
}
# 上位类：丢弃（不单独成类，也不合并）
PARENT = {
    "Animal", "Domestic_sounds_and_home_sounds", "Human_voice", "Vehicle",
    "Mechanisms", "Tools", "Liquid", "Glass", "Wood", "Hands", "Explosion",
    "Alarm", "Speech", "Singing", "Male_voice", "Female_voice",
    "Crowd", "Domestic_animals_and_pets", "Wild_animals", "Bird",
    "Breathing", "Respiratory_sounds", "Human_group_actions", "Sound_effects",
    "Ambient_noise", "Background_noise", "Noise", "Fart", "Burping_and_eructation",
    "Water", "Wind", "Fire", "Crackle", "Alarm_clock", "Sound_effect",
    "Music", "Musical_instrument", "Percussion",
    "Livestock_and_farm_animals_and_working_animals",
    "Domestic_animals_and_pets",
}


def main() -> None:
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    esc_counts = Counter(r["category"] for r in rows)
    us_rows = [json.loads(l) for l in
               (US8K / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    us_counts = Counter(r["label"] for r in us_rows)
    fsd = Counter(json.loads((ROOT / "runs" / "fsd50k_counts.json").read_text(encoding="utf-8"))["counts"])

    vocab = {}
    for c, n in esc_counts.items():
        vocab[c] = {"sources": {"esc50": n}, "total": n, "zh": None}
    for c, n in us_counts.items():
        canon = US8K2ESC.get(c, c)
        v = vocab.setdefault(canon, {"sources": {}, "total": 0, "zh": None})
        v["sources"]["us8k"] = n
        v["total"] += n

    mapping, dropped, merged_music = {}, [], 0
    for label, n in fsd.items():
        if label in FSD2ESC and FSD2ESC[label]:
            canon = FSD2ESC[label]
            mapping[label] = canon
            v = vocab.setdefault(canon, {"sources": {}, "total": 0, "zh": None})
            v["sources"]["fsd50k"] = v["sources"].get("fsd50k", 0) + n
            v["total"] += n
            continue
        if label in SPEECH_LABELS:
            mapping[label] = "speech"
            v = vocab.setdefault("speech", {"sources": {}, "total": 0, "zh": "人声/语音"})
            v["sources"]["fsd50k"] = v["sources"].get("fsd50k", 0) + n
            v["total"] += n
            continue
        if MUSIC_PAT.search(label) or label in MUSIC_EXTRA:
            merged_music += n
            mapping[label] = "music"
            continue
        if label in PARENT:
            dropped.append(label)
            continue
        # 其余细化标签：保留原名
        mapping[label] = label
        v = vocab.setdefault(label, {"sources": {}, "total": 0, "zh": None})
        v["sources"]["fsd50k"] = n
        v["total"] += n

    vocab["music"] = {"sources": {"fsd50k": merged_music}, "total": merged_music, "zh": "音乐（合并）"}

    # 采样上限：music 只要「有无」的判别力，不需要细分，因此只取少量
    CAP_MUSIC = 300
    CAP_DEFAULT = 200
    for k, v in vocab.items():
        if k == "music":
            v["cap"] = CAP_MUSIC
        elif k in esc_counts:
            v["cap"] = esc_counts[k]          # ESC 全量（每类 40）
        else:
            v["cap"] = min(CAP_DEFAULT, v["total"])
        v["plan"] = min(v["total"], v["cap"])

    ordered = sorted(vocab.items(), key=lambda kv: -kv[1]["total"])
    classes = [k for k, _ in ordered]

    (ROOT / "runs" / "vocab.json").write_text(json.dumps({
        "classes": classes,
        "n_classes": len(classes),
        "counts": {k: v for k, v in ordered},
        "fsd_mapping": mapping,
        "dropped_parents": sorted(dropped),
        "n_music_labels_merged": sum(1 for l in fsd if MUSIC_PAT.search(l)),
        "music_clips": merged_music,
        "caps": {"music": CAP_MUSIC, "default": CAP_DEFAULT},
        "plan_total": sum(v["plan"] for v in vocab.values()),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [f"# 最终输出词表（{len(classes)} 类）", "",
          "规则：ESC-50 全保留；US8K 独有的 8 类加入；FSD50K 只取**细化标签**，"
          "音乐类全部合并成 `music`，上位类丢弃。", "",
          "| # | 类名 | ESC-50 | US8K | FSD50K | 合计 |", "|---|---|---|---|---|---|"]
    for i, (k, v) in enumerate(ordered, 1):
        s = v["sources"]
        md.append(f"| {i} | `{k}` | {s.get('esc50', 0)} | {s.get('us8k', 0)} | "
                  f"{s.get('fsd50k', 0)} | {v['total']} |")
    md += ["", "## 采样上限（music 只判有无，取少量）", "",
           "| 类别 | 上限 | 依据 |", "|---|---|---|",
           "| music | **300** | 只要「有音乐/没音乐」的判别力，不做细分 |",
           "| ESC-50 的 50 类 | 各自全量 40 | 核心评测集，全用 |",
           "| 其他（US8K 独有 + FSD 叶子） | 200 | 够学判别，不让长尾类挤压 |",
           "", f"按上限采样后的预训练池：**{sum(v['plan'] for v in vocab.values())} 条**"]
    md += ["", f"FSD 音乐标签合并了 {sum(1 for l in fsd if MUSIC_PAT.search(l))} 个名字、"
               f"{merged_music} 条片段 → `music`。",
           f"丢弃的上位类 {len(dropped)} 个：{', '.join(sorted(dropped))}"]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "VOCAB.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"最终词表 {len(classes)} 类")
    print(f"  其中 ESC-50 {len(esc_counts)}、US8K 贡献 {len(us_counts)}、"
          f"FSD 新增 {sum(1 for k, v in vocab.items() if set(v['sources']) == {'fsd50k'})}")
    print(f"  music 合并 {sum(1 for l in fsd if MUSIC_PAT.search(l))} 个标签 / {merged_music} 条")
    print(f"  丢弃上位类 {len(dropped)} 个")
    print("→ runs/vocab.json, docs/VOCAB.md")


if __name__ == "__main__":
    main()
