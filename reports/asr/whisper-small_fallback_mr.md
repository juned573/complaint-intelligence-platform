# ASR evaluation: whisper-small_fallback_mr

- Model: `openai/whisper-small`  |  Decoding: `fallback`  |  Language: given to the model  |  Date: 2026-12-08
- Clips scored: 146  |  Skipped by quality checks: 4  |  Total run time: 52.2 min on CPU

## Scores

| Language | Source | Clips | WER | CER | Avg. clip length | Real-time factor |
|---|---|---|---|---|---|---|
| Marathi | fleurs | 146 | 108.0% | 43.7% | 13.3s | 1.61 |

Real-time factor = processing time / audio length (below 1.0 is faster than real time).

## By speaker gender

An overall score can hide a model that works worse for one group of speakers.

| Language | Gender | Clips | WER | CER |
|---|---|---|---|---|
| Marathi | female | 46 | 100.8% | 38.0% |
| Marathi | male | 100 | 111.3% | 46.3% |

## Very quiet recordings vs normal recordings

| Language | Recordings | Clips | WER | CER |
|---|---|---|---|---|
| Marathi | very quiet | 8 | 102.1% | 46.4% |
| Marathi | normal | 138 | 108.3% | 43.6% |

## Likely causes of errors (automatic tags)

| Language | Tag | Clips |
|---|---|---|
| Marathi | number_mismatch | 41 |
| Marathi | english_words | 9 |
| Marathi | hallucination | 9 |
| Marathi | wrong_script | 7 |

## Worst public-dataset clips (FLEURS)

| Clip | WER | Tags | Reference | Model output |
|---|---|---|---|---|
| fleurs_mr_test_16563650785417197668 | 246.2% | hallucination|number_mismatch|english_words | 802 11 एन मानक 2 4ghz आणि 5 0ghz वारंवारता दोन्हीवर कार्यरत आहे | अच्छे दोन प्वाँट अख्रा एन मास्क दोन प्वाँट चार गिगा़्ट सानी पाँच पाँचुन्चिण गिगा़्ट वारम भारत ता दोनिन वर कारे रद आहे अच्छाँ ता प्वाँट अच्छाँ ता प्वाँट अच्छाँ ता प्वाँट अच्छाँ ता प्व |
| fleurs_mr_test_8921394327269512169 | 207.7% | hallucination | रुग्णालयाने संसर्गाची शक्यता टाळण्यासाठी रुग्णांना इतरांपासून वेगळे करण्याच्या नियमासह संसर्ग नियंत्रणाचे नियम पाळले | रुगना लया ने संसर्गा ची शक्केत ता ता ता ने से ती रुगना ना इत्रान पस वेगले करने चा नेम अस संसर्गा नेंत्र ना चेम नेम पाली |
| fleurs_mr_test_1468033267593350584 | 178.9% | hallucination|number_mismatch|english_words | हे दक्षिण आफ्रिकेच्या मुख्य आकर्षणांपैकी 1 आहे आणि हे दक्षिण आफ्रिकेच्या राष्ट्रीय उद्यानांचे sanp पर्क्स प्रमुख चिन्ह मानले जाते | इत रख्षी नापुरिकेचा मुख्या खाअ से नापाएक्र ओवे के औधना रग्वादी अमड़ा औधना फाटन कुज़ तकचा वौर्तारिच से साहर् मूथी से आए साभ छव्नुत न चलाढबातर चण्म of the government for all these events |
| fleurs_mr_test_2129898952760871282 | 172.2% | hallucination|number_mismatch | झोपेतील व्यत्यत ही साधारण झोपेच्या कालावधीत मुद्दाम उठण्याची आणि काही काळानंतर १० ६० मिनिटांनी परत झोपण्याची प्रक्रिया आहे | जब पे तिल वे ये ते ही चादर जब जब चाल वेदे त मदा मुथने च्या निक आई खाल आन तर दाप शते शाथ मिनिता निक पर जब ने च्या आई है |
| fleurs_mr_test_12192869208940769385 | 156.5% | hallucination | हॉंग कॉंग बेटांमुळे त्याच्या आजूबाजूच्या परिसराला हॉंग कॉंग हे नाव प्राप्त झाले आहे आणि ही जागा अनेक पर्यटकांच्या येथील भेटींचे मुख्य कारण असते | अग्गंग बेटा मुले तेंचा आजु भाजुचा पूर सरगला अग्गंग नव प्रप्त जाले आई आनी जागा अनिक पुरेटगान चा एठिल भेटी ची मुख्य खारनस्ते अग्गंग नव प्रप्त जाले आई आनी जागा अनिक पुरेटगान चा एठिल भेटी ची म |
| fleurs_mr_test_11142397557061176704 | 155.6% | hallucination | पाण्यात शिरलेल्या कोणत्याही गोष्टीवर त्याने हल्ला केला अगदी टी रेक्ससारखा प्रचंड डायनासोरची देखील त्याच्याशी तुलना होऊ शकत नाही | पानेज शिड़े ले ले आ कुन ते ही गुष्टी वर तयने हला के ला अग्दी ती रेक्स सर्खा प्रच्चन्द तयना सोर्ची देखिल तया चाशी तुन आ हो शकत नहीं |
| fleurs_mr_test_763738064654441307 | 153.8% | hallucination | वन्यजीवांचा विचार केल्यास मादागास्कर आतापर्यंत सर्वात मोठे आहे आणि एक स्वतःच खंड आहे | वन्ने जीवान तविचार के लिया स्मादा गास्त करा दा परे नत तवरात मोट्या है नि एक वत स्वता हच कडणडा है |
| fleurs_mr_test_12290537891051065113 | 147.4% | english_words | माउ चळवळीने आयोजित केलेल्या स्वातंत्र्यासाठीच्या संघर्षावेळी शहरातील शांततापूर्ण सभेची परिणती सर्वोच्च प्रमुख तापुआ तामासेसे लीलोफी iii यांच्या हत्येत झाली | वाउ चलोने न आवजित के लेला स्वाटंद्र साटिचा संगर चावेलिशा रातिल शान्थ ता पुर्न सबेच पर इनिति सरोच प्रमोग ता पुः तमासेज लिलो पी याई जा दे जाली |
| fleurs_mr_test_12177789574511043494 | 147.1% | wrong_script|number_mismatch | पेनिन्सुलाच्या १२० किमी उत्तरेला द्वीपसमूह आहे व्हिला लास एस्ट्रेलासच्या वसाहतीसह किंग जॉर्ज हे बेट सर्वात मोठे आहे | penin sula cha 1120 kemi uta rela dweep samuha aa he vila las astrelas chi vasati sa king gorg he belt sarwaat mothe aa he |
| fleurs_mr_test_15390807211496476635 | 145.5% | hallucination | जानकार्लो फिसिकेलाचा गाडीवरील ताबा सुटला आणि शर्यत सुरू झाल्यावर लगेचच संपली | जान कार लो फिसी केला चा गाडी वरील ताबा सुत्तला और शर्याद सुरुज हाले वर लगेचा च्सम्प्ली |
