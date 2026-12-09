# ASR evaluation: whisper-small-mr-finetuned_fallback_en

- Model: `models/whisper-small-mr`  |  Decoding: `fallback`  |  Language: given to the model  |  Date: 2026-12-09
- Clips scored: 150  |  Skipped by quality checks: 0  |  Total run time: 20.2 min on CPU

## Scores

| Language | Source | Clips | WER | CER | Avg. clip length | Real-time factor |
|---|---|---|---|---|---|---|
| English | fleurs | 150 | 7.2% | 3.2% | 9.5s | 0.85 |

Real-time factor = processing time / audio length (below 1.0 is faster than real time).

## By speaker gender

An overall score can hide a model that works worse for one group of speakers.

| Language | Gender | Clips | WER | CER |
|---|---|---|---|---|
| English | female | 101 | 7.0% | 3.0% |
| English | male | 49 | 7.7% | 3.7% |

## Very quiet recordings vs normal recordings

| Language | Recordings | Clips | WER | CER |
|---|---|---|---|---|
| English | very quiet | 117 | 7.4% | 3.2% |
| English | normal | 33 | 6.7% | 3.4% |

## Likely causes of errors (automatic tags)

| Language | Tag | Clips |
|---|---|---|
| English | number_mismatch | 7 |

## Worst public-dataset clips (FLEURS)

| Clip | WER | Tags | Reference | Model output |
|---|---|---|---|---|
| fleurs_en_test_14648010410081654131 | 50.0% |  | do not deface the site by marking or scratching graffiti into structures | yunanti faces this type by marking or scratching graffiti and structures |
| fleurs_en_test_11974497390699501411 | 33.3% |  | the find also grants insight into the evolution of feathers in birds | the find also crats inside until the evolution of feathers and birds |
| fleurs_en_test_3866409166763965048 | 33.3% |  | the ruling party south west africa people s organisation swapo also retained a majority in the parliamentary elections | the ruling party s southwest africa people s organization swapo also reaching the majority of the parliamentary elections |
| fleurs_en_test_18050107333341461921 | 31.8% |  | the archipelago lies 120 km north of the peninsula the largest is king george island with the settlement of villa las estrellas | the archipelago lies 120km north of peninsula the largest is king george island with a settlement of villa de la sistre |
| fleurs_en_test_4446007980468141561 | 26.8% |  | while this is often only an inaccurate stereotype the best way to get along in paris still is to be on your best behavior acting like someone who is bien élevé well brought up it will make getting about considerably easier | while it is often an inaccurate stereotype the best way to get along in paris is to still be on your best behavior acting like somebody who is beyond the ill being well brought up it would make getting around about considerably easier |
| fleurs_en_test_15592925372393530543 | 25.0% | number_mismatch | prides are made up of one to three related adult males along with as many as thirty females and cubs | prydes are made up of 1 3 related adult males along with as many as 30 females and cubs |
| fleurs_en_test_5865390219641610051 | 22.2% |  | the u s corps of engineers estimated that 6 inches of rainfall could breach the previously damaged levees | the u s corps of engineers estimated a 6 in array fall could breach the previously damaged levees |
| fleurs_en_test_1701461929359257439 | 22.2% |  | the tenth named storm of the atlantic hurricane season subtropical storm jerry formed in the atlantic ocean today | the tashnyi storm of the atlantic hurricane season sub tropic storm jerry formed in the atlantic ocean today |
| fleurs_en_test_10768814098664478369 | 21.7% |  | the other nominations include best picture director cinematography costume design film editing original score production design sound editing sound mixing and original screenplay | the other nominations include beth s picture director of cinematography cosmic design film editing original score progression design sound editing sound mixing and original screenplay |
| fleurs_en_test_2642023010607031328 | 21.4% |  | during the struggle for independence organised by the mau movement a peaceful gathering in the town resulted in the killing of the paramount chief tupua tamasese lealofi iii | during the struggle for independence organized by the mao movement a peaceful gathering in the town resulted in the killing of the paramount chief tupua tamase se the olofi iii |
