# Qualitative error analysis (held-out test set)


## both_correct (3421 test headlines)

| headline | true | RNN p | LSTM p | note |
|---|---|---|---|---|
| lin-manuel miranda and the rock made a musical parody about millennials | genuine | 0.00 | 0.00 | strong lexical/stylistic cues shared by both models (e.g. Onion-style phrasing) |
| why i went to the paris climate talks | genuine | 0.00 | 0.00 | strong lexical/stylistic cues shared by both models (e.g. Onion-style phrasing) |
| what you should know before making a major life change | genuine | 0.00 | 0.00 | strong lexical/stylistic cues shared by both models (e.g. Onion-style phrasing) |
| the best and worst movies of 2015 | genuine | 0.00 | 0.00 | strong lexical/stylistic cues shared by both models (e.g. Onion-style phrasing) |
| how caitlyn jenner is helping me be a better me | genuine | 0.00 | 0.00 | strong lexical/stylistic cues shared by both models (e.g. Onion-style phrasing) |
| i need feminism, so why do some feminists exclude me? | genuine | 0.00 | 0.00 | strong lexical/stylistic cues shared by both models (e.g. Onion-style phrasing) |
| here's what cops and their supporters are saying about the sandra bland arrest video | genuine | 0.00 | 0.00 | strong lexical/stylistic cues shared by both models (e.g. Onion-style phrasing); 2 out-of-vocabulary tokens hide possible cues |
| pregnant kim kardashian and kylie jenner rock sister crop tops | genuine | 0.00 | 0.00 | strong lexical/stylistic cues shared by both models (e.g. Onion-style phrasing) |

## lstm_only (192 test headlines)

| headline | true | RNN p | LSTM p | note |
|---|---|---|---|---|
| 'the president show' sends 'trump' to boot camp with transgender soldiers | genuine | 0.90 | 0.07 | gated memory carried earlier context to the end; the RNN's state drifted; 2 out-of-vocabulary tokens hide possible cues |
| meryl streep and tom hanks have too much fun playing each other's characters | genuine | 0.90 | 0.08 | gated memory carried earlier context to the end; the RNN's state drifted |
| florida police warn public against taking law into own hands unless it's that law specifically designed for you to do that | sarcastic | 0.17 | 0.98 | gated memory carried earlier context to the end; the RNN's state drifted; long headline: the RNN's final state is dominated by the last few words |
| sushi-themed kitkats are coming to japan for valentine's day | genuine | 0.81 | 0.07 | gated memory carried earlier context to the end; the RNN's state drifted; 2 out-of-vocabulary tokens hide possible cues |
| bob corker accuses wolf blitzer of 'having a great time' pressing him about tax bill vote | genuine | 0.93 | 0.21 | gated memory carried earlier context to the end; the RNN's state drifted; 3 out-of-vocabulary tokens hide possible cues; long headline: the RNN's final state is dominated by the last few words |
| gordon ramsay's 5 basic cooking lessons involve no anger, lots of helpful tips | genuine | 0.74 | 0.02 | gated memory carried earlier context to the end; the RNN's state drifted; 2 out-of-vocabulary tokens hide possible cues |
| 34 perfectly snarky tweets about 'the bachelor,' episode 3 | genuine | 0.92 | 0.20 | gated memory carried earlier context to the end; the RNN's state drifted |
| trump rebuffs his opioid task force, declines to declare state of emergency | genuine | 0.91 | 0.20 | gated memory carried earlier context to the end; the RNN's state drifted; 2 out-of-vocabulary tokens hide possible cues |

## rnn_only (220 test headlines)

| headline | true | RNN p | LSTM p | note |
|---|---|---|---|---|
| tired but changed-for-the-better friends meet at bar to discuss their thematically linked days | sarcastic | 0.95 | 0.03 | LSTM missed it - likely over-fitting to a misleading word; a useful counter-example; long headline: the RNN's final state is dominated by the last few words |
| ted cruz makes it too easy to point out the hypocrisy of his latest campaign ad | genuine | 0.09 | 0.95 | LSTM missed it - likely over-fitting to a misleading word; a useful counter-example; long headline: the RNN's final state is dominated by the last few words |
| before-and-after airbrushing image alerts fashion industry to evil of its ways | sarcastic | 0.82 | 0.01 | LSTM missed it - likely over-fitting to a misleading word; a useful counter-example; 2 out-of-vocabulary tokens hide possible cues |
| report: we don't make any money if you don't click the fucking link | sarcastic | 0.81 | 0.01 | LSTM missed it - likely over-fitting to a misleading word; a useful counter-example |
| new york times seeks court order to remove tuesdays with morrie from bestseller list | sarcastic | 0.87 | 0.08 | LSTM missed it - likely over-fitting to a misleading word; a useful counter-example; 3 out-of-vocabulary tokens hide possible cues |
| william barr assures senate he will let donald trump finish his job without any interference | sarcastic | 0.91 | 0.12 | LSTM missed it - likely over-fitting to a misleading word; a useful counter-example; long headline: the RNN's final state is dominated by the last few words |
| undercurrent of inequality and fear roiling just beneath surface of '50s-themed diner | sarcastic | 0.88 | 0.09 | LSTM missed it - likely over-fitting to a misleading word; a useful counter-example; 4 out-of-vocabulary tokens hide possible cues |
| a ray of hope for lesbian veteran denied burial next to wife? | genuine | 0.01 | 0.78 | LSTM missed it - likely over-fitting to a misleading word; a useful counter-example |

## both_wrong (443 test headlines)

| headline | true | RNN p | LSTM p | note |
|---|---|---|---|---|
| this the fuck harness sex shop worker has at home | sarcastic | 0.01 | 0.00 | irony needs world knowledge or is label-noisy; neither model has more than surface cues |
| trump retweets video from anti-muslim hate group | sarcastic | 0.01 | 0.01 | irony needs world knowledge or is label-noisy; neither model has more than surface cues |
| christianity: is your family at risk? | sarcastic | 0.01 | 0.01 | irony needs world knowledge or is label-noisy; neither model has more than surface cues; very short headline: little context to exploit |
| controversial theory suggests aliens may have built ancient egypt's intergalactic spaceport | sarcastic | 0.01 | 0.01 | irony needs world knowledge or is label-noisy; neither model has more than surface cues; 3 out-of-vocabulary tokens hide possible cues |
| politicians ignoring the dangers of jowl implants | sarcastic | 0.02 | 0.00 | irony needs world knowledge or is label-noisy; neither model has more than surface cues; 2 out-of-vocabulary tokens hide possible cues |
| comey: 'what can i say, i'm just a catty bitch from new jersey and i live for drama' | sarcastic | 0.01 | 0.00 | irony needs world knowledge or is label-noisy; neither model has more than surface cues; 2 out-of-vocabulary tokens hide possible cues; long headline: the RNN's final state is dominated by the last few words |
| man surprises girlfriend by drawing them in different animation styles | genuine | 0.98 | 1.00 | irony needs world knowledge or is label-noisy; neither model has more than surface cues |
| this bus stop must be near culinary school | sarcastic | 0.01 | 0.01 | irony needs world knowledge or is label-noisy; neither model has more than surface cues |