# 全部标签表

三个数据集的标签总量：**ESC-50 50 类** + **UrbanSound8K 10 类** +
**FSD50K 200 个 AudioSet 标签**。下面是可直接拿去当输出词表的统一列表。

## 一、ESC-50（50 类，每类 40 条）

| # | 标签 | 中文 | 条数 |
|---|---|---|---|
| 1 | `airplane` | 飞机 | 40 |
| 2 | `breathing` | 呼吸 | 40 |
| 3 | `brushing_teeth` | 刷牙 | 40 |
| 4 | `can_opening` | 开罐 | 40 |
| 5 | `car_horn` | 汽车喇叭 | 40 |
| 6 | `cat` | 猫 | 40 |
| 7 | `chainsaw` | 电锯 | 40 |
| 8 | `chirping_birds` | 鸟鸣 | 40 |
| 9 | `church_bells` | 教堂钟声 | 40 |
| 10 | `clapping` | 鼓掌 | 40 |
| 11 | `clock_alarm` | 闹钟 | 40 |
| 12 | `clock_tick` | 钟表滴答 | 40 |
| 13 | `coughing` | 咳嗽 | 40 |
| 14 | `cow` | 牛 | 40 |
| 15 | `crackling_fire` | 柴火噼啪 | 40 |
| 16 | `crickets` | 蟋蟀 | 40 |
| 17 | `crow` | 乌鸦 | 40 |
| 18 | `crying_baby` | 婴儿哭声 | 40 |
| 19 | `dog` | 狗 | 40 |
| 20 | `door_wood_creaks` | 木门吱呀 | 40 |
| 21 | `door_wood_knock` | 敲门 | 40 |
| 22 | `drinking_sipping` | 喝水 | 40 |
| 23 | `engine` | 引擎 | 40 |
| 24 | `fireworks` | 烟花 | 40 |
| 25 | `footsteps` | 脚步 | 40 |
| 26 | `frog` | 青蛙 | 40 |
| 27 | `glass_breaking` | 玻璃破碎 | 40 |
| 28 | `hand_saw` | 手锯 | 40 |
| 29 | `helicopter` | 直升机 | 40 |
| 30 | `hen` | 母鸡 | 40 |
| 31 | `insects` | 昆虫 | 40 |
| 32 | `keyboard_typing` | 打字 | 40 |
| 33 | `laughing` | 笑声 | 40 |
| 34 | `mouse_click` | 鼠标点击 | 40 |
| 35 | `pig` | 猪 | 40 |
| 36 | `pouring_water` | 倒水 | 40 |
| 37 | `rain` | 雨声 | 40 |
| 38 | `rooster` | 公鸡 | 40 |
| 39 | `sea_waves` | 海浪 | 40 |
| 40 | `sheep` | 羊 | 40 |
| 41 | `siren` | 警笛 | 40 |
| 42 | `sneezing` | 打喷嚏 | 40 |
| 43 | `snoring` | 打鼾 | 40 |
| 44 | `thunderstorm` | 雷雨 | 40 |
| 45 | `toilet_flush` | 冲马桶 | 40 |
| 46 | `train` | 火车 | 40 |
| 47 | `vacuum_cleaner` | 吸尘器 | 40 |
| 48 | `washing_machine` | 洗衣机 | 40 |
| 49 | `water_drops` | 水滴 | 40 |
| 50 | `wind` | 风声 | 40 |

## 二、UrbanSound8K（10 类，8732 条）

| # | 标签 | 中文 | 条数 | 并入 ESC 的 |
|---|---|---|---|---|
| 1 | `air_conditioner` | 空调 | 1000 | — |
| 2 | `car_horn` | 汽车喇叭 | 429 | `car_horn` |
| 3 | `children_playing` | 儿童玩耍 | 1000 | — |
| 4 | `dog_bark` | 狗吠 | 1000 | `dog` |
| 5 | `drilling` | 钻孔 | 1000 | — |
| 6 | `engine_idling` | 引擎怠速 | 1000 | — |
| 7 | `gun_shot` | 枪声 | 374 | — |
| 8 | `jackhammer` | 破碎锤 | 1000 | — |
| 9 | `siren` | 警笛 | 929 | `siren` |
| 10 | `street_music` | 街头音乐 | 1000 | — |

## 三、FSD50K（200 个 AudioSet 标签，按条数排序）

★ = 上位类（`Animal` / `Human_voice` 这种），建议**不要**放进输出词表。

| # | 标签 | 条数 | 上位类 |
|---|---|---|---|
| 1 | `Music` | 12767 | ★ |
| 2 | `Musical_instrument` | 12763 | ★ |
| 3 | `Domestic_sounds_and_home_sounds` | 4711 | ★ |
| 4 | `Human_voice` | 4020 | ★ |
| 5 | `Animal` | 3275 | ★ |
| 6 | `Percussion` | 3152 | ★ |
| 7 | `Vehicle` | 2680 | ★ |
| 8 | `Wind_instrument_and_woodwind_instrument` | 2548 |  |
| 9 | `Bowed_string_instrument` | 1924 |  |
| 10 | `Plucked_string_instrument` | 1916 |  |
| 11 | `Guitar` | 1821 |  |
| 12 | `Wild_animals` | 1641 | ★ |
| 13 | `Speech` | 1469 | ★ |
| 14 | `Keyboard_(musical)` | 1428 |  |
| 15 | `Motor_vehicle_(road)` | 1399 |  |
| 16 | `Water` | 1360 | ★ |
| 17 | `Alarm` | 1280 | ★ |
| 18 | `Drum` | 1204 |  |
| 19 | `Bird` | 1189 | ★ |
| 20 | `Liquid` | 1125 | ★ |
| 21 | `Explosion` | 1122 | ★ |
| 22 | `Mechanisms` | 1073 | ★ |
| 23 | `Door` | 1056 |  |
| 24 | `Domestic_animals_and_pets` | 1054 | ★ |
| 25 | `Glass` | 974 | ★ |
| 26 | `Brass_instrument` | 949 |  |
| 27 | `Laughter` | 933 | ★ |
| 28 | `Engine` | 854 |  |
| 29 | `Respiratory_sounds` | 822 | ★ |
| 30 | `Bell` | 798 | ★ |
| 31 | `Human_group_actions` | 792 | ★ |
| 32 | `Tools` | 788 | ★ |
| 33 | `Piano` | 779 |  |
| 34 | `Dog` | 752 |  |
| 35 | `Snare_drum` | 741 |  |
| 36 | `Car` | 673 |  |
| 37 | `Cymbal` | 669 |  |
| 38 | `Rail_transport` | 637 |  |
| 39 | `Trumpet` | 581 |  |
| 40 | `Hands` | 573 | ★ |
| 41 | `Acoustic_guitar` | 538 |  |
| 42 | `Fart` | 533 | ★ |
| 43 | `Singing` | 523 | ★ |
| 44 | `Telephone` | 520 |  |
| 45 | `Livestock_and_farm_animals_and_working_animals` | 515 |  |
| 46 | `Electric_guitar` | 506 |  |
| 47 | `Bird_vocalization_and_bird_call_and_bird_song` | 502 |  |
| 48 | `Rain` | 500 |  |
| 49 | `Thunderstorm` | 469 |  |
| 50 | `Hi-hat` | 458 |  |
| 51 | `Thunder` | 455 |  |
| 52 | `Coin_(dropping)` | 437 |  |
| 53 | `Breathing` | 431 | ★ |
| 54 | `Bark` | 414 |  |
| 55 | `Shatter` | 414 |  |
| 56 | `Fireworks` | 402 |  |
| 57 | `Applause` | 400 |  |
| 58 | `Female_speech_and_woman_speaking` | 393 |  |
| 59 | `Male_speech_and_man_speaking` | 391 |  |
| 60 | `Squeak` | 389 |  |
| 61 | `Fire` | 385 | ★ |
| 62 | `Insect` | 383 |  |
| 63 | `Clapping` | 378 |  |
| 64 | `Walk_and_footsteps` | 377 |  |
| 65 | `Splash_and_splatter` | 374 |  |
| 66 | `Slam` | 351 |  |
| 67 | `Gunshot_and_gunfire` | 348 |  |
| 68 | `Drum_kit` | 341 |  |
| 69 | `Train` | 338 |  |
| 70 | `Dishes_and_pots_and_pans` | 330 |  |
| 71 | `Bass_guitar` | 322 |  |
| 72 | `Organ` | 313 |  |
| 73 | `Subway_and_metro_and_underground` | 305 |  |
| 74 | `Cat` | 303 |  |
| 75 | `Camera` | 300 |  |
| 76 | `Thump_and_thud` | 299 |  |
| 77 | `Wind` | 294 | ★ |
| 78 | `Sink_(filling_or_washing)` | 292 |  |
| 79 | `Zipper_(clothing)` | 291 |  |
| 80 | `Mallet_percussion` | 287 |  |
| 81 | `Wood` | 285 | ★ |
| 82 | `Typing` | 284 |  |
| 83 | `Crowd` | 282 | ★ |
| 84 | `Water_tap_and_faucet` | 280 |  |
| 85 | `Cough` | 279 |  |
| 86 | `Tearing` | 276 |  |
| 87 | `Cutlery_and_silverware` | 274 |  |
| 88 | `Whoosh_and_swoosh_and_swish` | 272 |  |
| 89 | `Knock` | 270 |  |
| 90 | `Chink_and_clink` | 265 |  |
| 91 | `Writing` | 255 |  |
| 92 | `Screaming` | 254 |  |
| 93 | `Rattle_(instrument)` | 253 |  |
| 94 | `Clock` | 252 |  |
| 95 | `Tap` | 248 |  |
| 96 | `Run` | 241 |  |
| 97 | `Ocean` | 239 |  |
| 98 | `Drip` | 232 |  |
| 99 | `Tambourine` | 229 |  |
| 100 | `Scratching_(performance_technique)` | 228 |  |
| 101 | `Fowl` | 224 |  |
| 102 | `Bus` | 223 |  |
| 103 | `Bass_drum` | 220 |  |
| 104 | `Crackle` | 220 |  |
| 105 | `Burping_and_eructation` | 219 | ★ |
| 106 | `Cheering` | 217 |  |
| 107 | `Shout` | 216 |  |
| 108 | `Crash_cymbal` | 214 |  |
| 109 | `Stream` | 214 |  |
| 110 | `Bicycle` | 211 |  |
| 111 | `Toilet_flush` | 206 |  |
| 112 | `Gong` | 206 |  |
| 113 | `Crumpling_and_crinkling` | 201 |  |
| 114 | `Sliding_door` | 196 |  |
| 115 | `Chirp_and_tweet` | 194 |  |
| 116 | `Crushing` | 190 |  |
| 117 | `Aircraft` | 184 |  |
| 118 | `Chewing_and_mastication` | 181 |  |
| 119 | `Harp` | 177 |  |
| 120 | `Strum` | 176 |  |
| 121 | `Cricket` | 176 |  |
| 122 | `Rattle` | 173 |  |
| 123 | `Meow` | 172 |  |
| 124 | `Cowbell` | 172 |  |
| 125 | `Power_tool` | 171 |  |
| 126 | `Marimba_and_xylophone` | 171 |  |
| 127 | `Motorcycle` | 170 |  |
| 128 | `Whispering` | 170 |  |
| 129 | `Keys_jangling` | 169 |  |
| 130 | `Drill` | 169 |  |
| 131 | `Boom` | 167 |  |
| 132 | `Waves_and_surf` | 167 |  |
| 133 | `Chime` | 166 |  |
| 134 | `Hammer` | 165 |  |
| 135 | `Harmonica` | 165 |  |
| 136 | `Hiss` | 164 |  |
| 137 | `Accelerating_and_revving_and_vroom` | 161 |  |
| 138 | `Child_speech_and_kid_speaking` | 158 |  |
| 139 | `Pour` | 154 |  |
| 140 | `Traffic_noise_and_roadway_noise` | 152 |  |
| 141 | `Drawer_open_or_close` | 151 |  |
| 142 | `Trickle_and_dribble` | 150 |  |
| 143 | `Bathtub_(filling_or_washing)` | 149 |  |
| 144 | `Engine_starting` | 144 |  |
| 145 | `Microwave_oven` | 140 |  |
| 146 | `Yell` | 139 |  |
| 147 | `Chicken_and_rooster` | 138 |  |
| 148 | `Female_singing` | 137 |  |
| 149 | `Gurgling` | 133 |  |
| 150 | `Finger_snapping` | 132 |  |
| 151 | `Computer_keyboard` | 130 |  |
| 152 | `Car_passing_by` | 126 |  |
| 153 | `Raindrop` | 119 |  |
| 154 | `Crack` | 118 |  |
| 155 | `Sawing` | 118 |  |
| 156 | `Vehicle_horn_and_car_horn_and_honking` | 115 |  |
| 157 | `Truck` | 110 |  |
| 158 | `Crying_and_sobbing` | 109 | ★ |
| 159 | `Idling` | 107 |  |
| 160 | `Doorbell` | 107 |  |
| 161 | `Boat_and_Water_vehicle` | 106 |  |
| 162 | `Scissors` | 106 |  |
| 163 | `Giggle` | 104 |  |
| 164 | `Fixed-wing_aircraft_and_airplane` | 101 |  |
| 165 | `Printer` | 100 |  |
| 166 | `Cupboard_open_or_close` | 98 |  |
| 167 | `Ringtone` | 97 |  |
| 168 | `Tick-tock` | 96 |  |
| 169 | `Fill_(with_liquid)` | 90 |  |
| 170 | `Screech` | 86 |  |
| 171 | `Skateboard` | 83 |  |
| 172 | `Church_bell` | 81 |  |
| 173 | `Male_singing` | 80 |  |
| 174 | `Buzz` | 80 |  |
| 175 | `Siren` | 77 |  |
| 176 | `Crow` | 75 | ★ |
| 177 | `Sigh` | 75 |  |
| 178 | `Bicycle_bell` | 73 |  |
| 179 | `Growling` | 72 |  |
| 180 | `Race_car_and_auto_racing` | 72 |  |
| 181 | `Gull_and_seagull` | 72 |  |
| 182 | `Frog` | 72 |  |
| 183 | `Packing_tape_and_duct_tape` | 70 |  |
| 184 | `Purr` | 68 |  |
| 185 | `Chatter` | 67 |  |
| 186 | `Frying_(food)` | 66 |  |
| 187 | `Wind_chime` | 66 |  |
| 188 | `Conversation` | 65 |  |
| 189 | `Boiling` | 65 |  |
| 190 | `Sneeze` | 64 |  |
| 191 | `Mechanical_fan` | 64 |  |
| 192 | `Speech_synthesizer` | 59 |  |
| 193 | `Chuckle_and_chortle` | 59 |  |
| 194 | `Gasp` | 58 |  |
| 195 | `Ratchet_and_pawl` | 57 |  |
| 196 | `Glockenspiel` | 56 |  |
| 197 | `Tick` | 52 |  |
| 198 | `Tabla` | 52 |  |
| 199 | `Accordion` | 52 |  |
| 200 | `Typewriter` | 51 |  |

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
