# ASR evaluation: whisper-small_fallback_en

- Model: `openai/whisper-small`  |  Decoding: `fallback`  |  Language: given to the model  |  Date: 2026-12-09
- Clips scored: 150  |  Skipped by quality checks: 0  |  Total run time: 20.0 min on CPU

## Scores

| Language | Source | Clips | WER | CER | Avg. clip length | Real-time factor |
|---|---|---|---|---|---|---|
| English | fleurs | 150 | 6.4% | 2.8% | 9.5s | 0.84 |

Real-time factor = processing time / audio length (below 1.0 is faster than real time).

## By speaker gender

An overall score can hide a model that works worse for one group of speakers.

| Language | Gender | Clips | WER | CER |
|---|---|---|---|---|
| English | female | 101 | 6.5% | 2.6% |
| English | male | 49 | 6.2% | 3.0% |

## Very quiet recordings vs normal recordings

| Language | Recordings | Clips | WER | CER |
|---|---|---|---|---|
| English | very quiet | 117 | 6.9% | 2.9% |
| English | normal | 33 | 4.8% | 2.4% |

## Likely causes of errors (automatic tags)

| Language | Tag | Clips |
|---|---|---|
| English | number_mismatch | 6 |

## Worst public-dataset clips (FLEURS)

| Clip | WER | Tags | Reference | Model output |
|---|---|---|---|---|
| fleurs_en_test_1038214857203833067 | 33.3% |  | through the night between 150 and 200 copies were made now known as dunlap broadsides | for the night between 150 and 200 copies were made now known as the inlap broad sides |
| fleurs_en_test_13732033283623109766 | 33.3% | number_mismatch | by 1976 thirty percent of machu picchu had been restored and restoration continues till today | by 1976 30 of machu picchu has been re distorted and restoration continues till today |
| fleurs_en_test_5865390219641610051 | 27.8% |  | the u s corps of engineers estimated that 6 inches of rainfall could breach the previously damaged levees | the us corps of engineers estimated a 6 inches array fall could breach the previously damaged levees |
| fleurs_en_test_3866409166763965048 | 27.8% |  | the ruling party south west africa people s organisation swapo also retained a majority in the parliamentary elections | the ruling party s southwest africa people s organization swapo also reaching the majority in the parliamentary elections |
| fleurs_en_test_15592925372393530543 | 25.0% | number_mismatch | prides are made up of one to three related adult males along with as many as thirty females and cubs | prydes are made up of 1 3 related adult males along with as many as 30 females and cubs |
| fleurs_en_test_4446007980468141561 | 24.4% |  | while this is often only an inaccurate stereotype the best way to get along in paris still is to be on your best behavior acting like someone who is bien élevé well brought up it will make getting about considerably easier | while it is often an inaccurate stereotype the best way to get along in paris is to still be on your best behavior acting like somebody who is beyond ill being well brought up it would make getting around about considerably easier |
| fleurs_en_test_1701461929359257439 | 22.2% |  | the tenth named storm of the atlantic hurricane season subtropical storm jerry formed in the atlantic ocean today | the tashny storm of the atlantic hurricane season sub tropic storm jerry formed in the atlantic ocean today |
| fleurs_en_test_2642023010607031328 | 21.4% |  | during the struggle for independence organised by the mau movement a peaceful gathering in the town resulted in the killing of the paramount chief tupua tamasese lealofi iii | during the struggle for independence organized by the mao movement a peaceful gathering in the town resulted in the killing of the paramount chief tupua tamase se the olofi iii |
| fleurs_en_test_17722393517246760407 | 19.2% |  | he was greeted by singapore s deputy prime minister wong kan seng and discussed trade and terrorism issues with the singapore prime minister lee hsien loong | he was greeted by singapore s deputy prime minister wang kang sang and discussed trade and terrorism issues with the singapore prime minister lee haseen long |
| fleurs_en_test_7632932253248030737 | 18.2% |  | it is one of the main attractions of south africa and it is considered the flagship of south african national parks sanparks | it s one of the main attractions of south africa and it s considered the flagship of south african national parks sand parks |
