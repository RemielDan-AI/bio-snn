# 数据集统计

| 数据集 | 样本数 | 类别数 | 每类最少 | 每类最多 | 时长 |
|---|---|---|---|---|---|
| ESC-50 | 2000 | 50 | 40 | 40 | 2.8 h |
| UrbanSound8K | 8732 | 10 | 374 | 1000 | 8.75 h |
| FSD50K | 40966 | 200 | 51 | 12767 | — |
| 真实录音(6 条) | 6 | 5 | — | — | 120 min |

## SNN 用的 10 类在三个数据集里的数量

| ESC-50 类 | ESC-50 | UrbanSound8K | FSD50K |
|---|---|---|---|
| dog | 40 | 1000 (dog_bark) | 752 |
| rain | 40 | — | 619 |
| sea_waves | 40 | — | 406 |
| crying_baby | 40 | — | 109 |
| clock_tick | 40 | — | 400 |
| sneezing | 40 | — | 64 |
| rooster | 40 | — | 213 |
| crackling_fire | 40 | — | 605 |
| chirping_birds | 40 | — | 696 |
| thunderstorm | 40 | — | 924 |

FSD50K 标签密度：1 个标签 6889 条、2 个标签 11632 条、3 个标签 11822 条、4 个标签 5794 条、5 个标签 4031 条、6 个标签 541 条、7 个标签 132 条、8 个标签 62 条、9 个标签 26 条、10 个标签 10 条、11 个标签 17 条、12 个标签 5 条、13 个标签 1 条、14 个标签 2 条、15 个标签 1 条、18 个标签 1 条

FSD50K 最多的 10 类：Music(12767)、Musical_instrument(12763)、Domestic_sounds_and_home_sounds(4711)、Human_voice(4020)、Animal(3275)、Percussion(3152)、Vehicle(2680)、Wind_instrument_and_woodwind_instrument(2548)、Bowed_string_instrument(1924)、Plucked_string_instrument(1916)
