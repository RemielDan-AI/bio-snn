# 最终输出词表（155 类）

规则：ESC-50 全保留；US8K 独有的 8 类加入；FSD50K 只取**细化标签**，音乐类全部合并成 `music`，上位类丢弃。

| # | 类名 | ESC-50 | US8K | FSD50K | 合计 |
|---|---|---|---|---|---|
| 1 | `music` | 0 | 0 | 46530 | 46530 |
| 2 | `speech` | 0 | 0 | 2476 | 2476 |
| 3 | `dog` | 40 | 1000 | 1166 | 2206 |
| 4 | `water_drops` | 40 | 0 | 1360 | 1400 |
| 5 | `Motor_vehicle_(road)` | 0 | 0 | 1399 | 1399 |
| 6 | `engine` | 40 | 0 | 1131 | 1171 |
| 7 | `Door` | 0 | 0 | 1056 | 1056 |
| 8 | `siren` | 40 | 929 | 77 | 1046 |
| 9 | `train` | 40 | 0 | 975 | 1015 |
| 10 | `children_playing` | 0 | 1000 | 0 | 1000 |
| 11 | `air_conditioner` | 0 | 1000 | 0 | 1000 |
| 12 | `street_music` | 0 | 1000 | 0 | 1000 |
| 13 | `engine_idling` | 0 | 1000 | 0 | 1000 |
| 14 | `jackhammer` | 0 | 1000 | 0 | 1000 |
| 15 | `drilling` | 0 | 1000 | 0 | 1000 |
| 16 | `laughing` | 40 | 0 | 933 | 973 |
| 17 | `thunderstorm` | 40 | 0 | 924 | 964 |
| 18 | `church_bells` | 40 | 0 | 879 | 919 |
| 19 | `chirping_birds` | 40 | 0 | 696 | 736 |
| 20 | `Car` | 0 | 0 | 673 | 673 |
| 21 | `rain` | 40 | 0 | 619 | 659 |
| 22 | `footsteps` | 40 | 0 | 618 | 658 |
| 23 | `crackling_fire` | 40 | 0 | 605 | 645 |
| 24 | `car_horn` | 40 | 429 | 115 | 584 |
| 25 | `Telephone` | 0 | 0 | 520 | 520 |
| 26 | `cat` | 40 | 0 | 475 | 515 |
| 27 | `sea_waves` | 40 | 0 | 406 | 446 |
| 28 | `clock_tick` | 40 | 0 | 400 | 440 |
| 29 | `Coin_(dropping)` | 0 | 0 | 437 | 437 |
| 30 | `insects` | 40 | 0 | 383 | 423 |
| 31 | `clapping` | 40 | 0 | 378 | 418 |
| 32 | `Shatter` | 0 | 0 | 414 | 414 |
| 33 | `Fireworks` | 0 | 0 | 402 | 402 |
| 34 | `Applause` | 0 | 0 | 400 | 400 |
| 35 | `Squeak` | 0 | 0 | 389 | 389 |
| 36 | `gun_shot` | 0 | 374 | 0 | 374 |
| 37 | `Splash_and_splatter` | 0 | 0 | 374 | 374 |
| 38 | `Slam` | 0 | 0 | 351 | 351 |
| 39 | `Gunshot_and_gunfire` | 0 | 0 | 348 | 348 |
| 40 | `wind` | 40 | 0 | 294 | 334 |
| 41 | `Dishes_and_pots_and_pans` | 0 | 0 | 330 | 330 |
| 42 | `hand_saw` | 40 | 0 | 287 | 327 |
| 43 | `keyboard_typing` | 40 | 0 | 284 | 324 |
| 44 | `coughing` | 40 | 0 | 279 | 319 |
| 45 | `Subway_and_metro_and_underground` | 0 | 0 | 305 | 305 |
| 46 | `Camera` | 0 | 0 | 300 | 300 |
| 47 | `Thump_and_thud` | 0 | 0 | 299 | 299 |
| 48 | `Sink_(filling_or_washing)` | 0 | 0 | 292 | 292 |
| 49 | `Zipper_(clothing)` | 0 | 0 | 291 | 291 |
| 50 | `Water_tap_and_faucet` | 0 | 0 | 280 | 280 |
| 51 | `Tearing` | 0 | 0 | 276 | 276 |
| 52 | `Cutlery_and_silverware` | 0 | 0 | 274 | 274 |
| 53 | `Whoosh_and_swoosh_and_swish` | 0 | 0 | 272 | 272 |
| 54 | `Knock` | 0 | 0 | 270 | 270 |
| 55 | `Chink_and_clink` | 0 | 0 | 265 | 265 |
| 56 | `Writing` | 0 | 0 | 255 | 255 |
| 57 | `Screaming` | 0 | 0 | 254 | 254 |
| 58 | `Tap` | 0 | 0 | 248 | 248 |
| 59 | `Drip` | 0 | 0 | 232 | 232 |
| 60 | `Scratching_(performance_technique)` | 0 | 0 | 228 | 228 |
| 61 | `airplane` | 40 | 0 | 184 | 224 |
| 62 | `Fowl` | 0 | 0 | 224 | 224 |
| 63 | `Bus` | 0 | 0 | 223 | 223 |
| 64 | `Cheering` | 0 | 0 | 217 | 217 |
| 65 | `crickets` | 40 | 0 | 176 | 216 |
| 66 | `Shout` | 0 | 0 | 216 | 216 |
| 67 | `Crash_cymbal` | 0 | 0 | 214 | 214 |
| 68 | `Stream` | 0 | 0 | 214 | 214 |
| 69 | `Bicycle` | 0 | 0 | 211 | 211 |
| 70 | `Toilet_flush` | 0 | 0 | 206 | 206 |
| 71 | `Gong` | 0 | 0 | 206 | 206 |
| 72 | `Crumpling_and_crinkling` | 0 | 0 | 201 | 201 |
| 73 | `Sliding_door` | 0 | 0 | 196 | 196 |
| 74 | `Crushing` | 0 | 0 | 190 | 190 |
| 75 | `Chewing_and_mastication` | 0 | 0 | 181 | 181 |
| 76 | `rooster` | 40 | 0 | 138 | 178 |
| 77 | `Strum` | 0 | 0 | 176 | 176 |
| 78 | `Rattle` | 0 | 0 | 173 | 173 |
| 79 | `Cowbell` | 0 | 0 | 172 | 172 |
| 80 | `Power_tool` | 0 | 0 | 171 | 171 |
| 81 | `Marimba_and_xylophone` | 0 | 0 | 171 | 171 |
| 82 | `Whispering` | 0 | 0 | 170 | 170 |
| 83 | `Keys_jangling` | 0 | 0 | 169 | 169 |
| 84 | `Boom` | 0 | 0 | 167 | 167 |
| 85 | `Chime` | 0 | 0 | 166 | 166 |
| 86 | `Hammer` | 0 | 0 | 165 | 165 |
| 87 | `Hiss` | 0 | 0 | 164 | 164 |
| 88 | `Accelerating_and_revving_and_vroom` | 0 | 0 | 161 | 161 |
| 89 | `Pour` | 0 | 0 | 154 | 154 |
| 90 | `Traffic_noise_and_roadway_noise` | 0 | 0 | 152 | 152 |
| 91 | `Drawer_open_or_close` | 0 | 0 | 151 | 151 |
| 92 | `Trickle_and_dribble` | 0 | 0 | 150 | 150 |
| 93 | `crying_baby` | 40 | 0 | 109 | 149 |
| 94 | `Bathtub_(filling_or_washing)` | 0 | 0 | 149 | 149 |
| 95 | `Engine_starting` | 0 | 0 | 144 | 144 |
| 96 | `Microwave_oven` | 0 | 0 | 140 | 140 |
| 97 | `Yell` | 0 | 0 | 139 | 139 |
| 98 | `Gurgling` | 0 | 0 | 133 | 133 |
| 99 | `Finger_snapping` | 0 | 0 | 132 | 132 |
| 100 | `Computer_keyboard` | 0 | 0 | 130 | 130 |
| 101 | `Car_passing_by` | 0 | 0 | 126 | 126 |
| 102 | `Crack` | 0 | 0 | 118 | 118 |
| 103 | `crow` | 40 | 0 | 75 | 115 |
| 104 | `frog` | 40 | 0 | 72 | 112 |
| 105 | `Truck` | 0 | 0 | 110 | 110 |
| 106 | `Doorbell` | 0 | 0 | 107 | 107 |
| 107 | `Boat_and_Water_vehicle` | 0 | 0 | 106 | 106 |
| 108 | `Scissors` | 0 | 0 | 106 | 106 |
| 109 | `pouring_water` | 40 | 0 | 65 | 105 |
| 110 | `sneezing` | 40 | 0 | 64 | 104 |
| 111 | `Giggle` | 0 | 0 | 104 | 104 |
| 112 | `Fixed-wing_aircraft_and_airplane` | 0 | 0 | 101 | 101 |
| 113 | `Printer` | 0 | 0 | 100 | 100 |
| 114 | `Cupboard_open_or_close` | 0 | 0 | 98 | 98 |
| 115 | `Ringtone` | 0 | 0 | 97 | 97 |
| 116 | `Fill_(with_liquid)` | 0 | 0 | 90 | 90 |
| 117 | `Screech` | 0 | 0 | 86 | 86 |
| 118 | `Skateboard` | 0 | 0 | 83 | 83 |
| 119 | `Buzz` | 0 | 0 | 80 | 80 |
| 120 | `Sigh` | 0 | 0 | 75 | 75 |
| 121 | `Bicycle_bell` | 0 | 0 | 73 | 73 |
| 122 | `Growling` | 0 | 0 | 72 | 72 |
| 123 | `Race_car_and_auto_racing` | 0 | 0 | 72 | 72 |
| 124 | `Gull_and_seagull` | 0 | 0 | 72 | 72 |
| 125 | `Packing_tape_and_duct_tape` | 0 | 0 | 70 | 70 |
| 126 | `Purr` | 0 | 0 | 68 | 68 |
| 127 | `Chatter` | 0 | 0 | 67 | 67 |
| 128 | `Frying_(food)` | 0 | 0 | 66 | 66 |
| 129 | `Wind_chime` | 0 | 0 | 66 | 66 |
| 130 | `Mechanical_fan` | 0 | 0 | 64 | 64 |
| 131 | `Chuckle_and_chortle` | 0 | 0 | 59 | 59 |
| 132 | `Gasp` | 0 | 0 | 58 | 58 |
| 133 | `Ratchet_and_pawl` | 0 | 0 | 57 | 57 |
| 134 | `Tabla` | 0 | 0 | 52 | 52 |
| 135 | `Typewriter` | 0 | 0 | 51 | 51 |
| 136 | `vacuum_cleaner` | 40 | 0 | 0 | 40 |
| 137 | `door_wood_knock` | 40 | 0 | 0 | 40 |
| 138 | `can_opening` | 40 | 0 | 0 | 40 |
| 139 | `fireworks` | 40 | 0 | 0 | 40 |
| 140 | `chainsaw` | 40 | 0 | 0 | 40 |
| 141 | `mouse_click` | 40 | 0 | 0 | 40 |
| 142 | `sheep` | 40 | 0 | 0 | 40 |
| 143 | `clock_alarm` | 40 | 0 | 0 | 40 |
| 144 | `cow` | 40 | 0 | 0 | 40 |
| 145 | `brushing_teeth` | 40 | 0 | 0 | 40 |
| 146 | `helicopter` | 40 | 0 | 0 | 40 |
| 147 | `drinking_sipping` | 40 | 0 | 0 | 40 |
| 148 | `hen` | 40 | 0 | 0 | 40 |
| 149 | `breathing` | 40 | 0 | 0 | 40 |
| 150 | `glass_breaking` | 40 | 0 | 0 | 40 |
| 151 | `snoring` | 40 | 0 | 0 | 40 |
| 152 | `toilet_flush` | 40 | 0 | 0 | 40 |
| 153 | `pig` | 40 | 0 | 0 | 40 |
| 154 | `washing_machine` | 40 | 0 | 0 | 40 |
| 155 | `door_wood_creaks` | 40 | 0 | 0 | 40 |

## 采样上限（music 只判有无，取少量）

| 类别 | 上限 | 依据 |
|---|---|---|
| music | **300** | 只要「有音乐/没音乐」的判别力，不做细分 |
| ESC-50 的 50 类 | 各自全量 40 | 核心评测集，全用 |
| 其他（US8K 独有 + FSD 叶子） | 200 | 够学判别，不让长尾类挤压 |

按上限采样后的预训练池：**18420 条**

FSD 音乐标签合并了 24 个名字、46530 条片段 → `music`。
丢弃的上位类 22 个：Alarm, Animal, Bird, Breathing, Burping_and_eructation, Crowd, Domestic_animals_and_pets, Domestic_sounds_and_home_sounds, Explosion, Fart, Glass, Hands, Human_group_actions, Human_voice, Liquid, Livestock_and_farm_animals_and_working_animals, Mechanisms, Respiratory_sounds, Tools, Vehicle, Wild_animals, Wood
