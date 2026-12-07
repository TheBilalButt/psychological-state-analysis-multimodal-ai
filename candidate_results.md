# Offline emotion experiments

These are separate experimental models. Streamlit still uses its original models. Run python train_candidates.py with the project dependencies and the RAVDESS speech ZIP in Downloads. Outputs go to models/candidates.

Text uses five grouped folds on 210 benchmark sentences. The saved text model was then fitted on all rows, so do not use those rows as an independent test. Voice uses 1,200 speech clips from actors 1-20 for training and 240 from actors 21-24 for testing. The seven-label control uses the same features and split. The merged score counts calm as neutral. These scores cannot be compared directly with the existing mixed-dataset score. No labeled face training set was available.

## text_cv

Accuracy 61.43%

| Label | Precision | Recall | F1 | Examples |
|---|---:|---:|---:|---:|
| anger | 0.457 | 0.533 | 0.492 | 30 |
| disgust | 0.783 | 0.600 | 0.679 | 30 |
| fear | 0.444 | 0.400 | 0.421 | 30 |
| joy | 0.541 | 0.667 | 0.597 | 30 |
| neutral | 0.719 | 0.767 | 0.742 | 30 |
| sadness | 0.667 | 0.600 | 0.632 | 30 |
| surprise | 0.759 | 0.733 | 0.746 | 30 |
| macro avg | 0.624 | 0.614 | 0.616 | 210 |
| weighted avg | 0.624 | 0.614 | 0.616 | 210 |

## voice7_control

Accuracy 49.58%

| Label | Precision | Recall | F1 | Examples |
|---|---:|---:|---:|---:|
| anger | 0.500 | 0.781 | 0.610 | 32 |
| disgust | 0.324 | 0.375 | 0.348 | 32 |
| fear | 0.652 | 0.469 | 0.545 | 32 |
| joy | 0.225 | 0.281 | 0.250 | 32 |
| neutral | 0.696 | 0.333 | 0.451 | 48 |
| sadness | 0.438 | 0.438 | 0.438 | 32 |
| surprise | 0.800 | 0.875 | 0.836 | 32 |
| macro avg | 0.519 | 0.507 | 0.497 | 240 |
| weighted avg | 0.531 | 0.496 | 0.494 | 240 |

## voice8

Accuracy 49.17%

| Label | Precision | Recall | F1 | Examples |
|---|---:|---:|---:|---:|
| anger | 0.500 | 0.781 | 0.610 | 32 |
| calm | 0.846 | 0.344 | 0.489 | 32 |
| disgust | 0.324 | 0.375 | 0.348 | 32 |
| fear | 0.652 | 0.469 | 0.545 | 32 |
| joy | 0.220 | 0.281 | 0.247 | 32 |
| neutral | 0.417 | 0.312 | 0.357 | 16 |
| sadness | 0.448 | 0.406 | 0.426 | 32 |
| surprise | 0.800 | 0.875 | 0.836 | 32 |
| macro avg | 0.526 | 0.480 | 0.482 | 240 |
| weighted avg | 0.533 | 0.492 | 0.491 | 240 |

## voice8_merged

Accuracy 49.58%

| Label | Precision | Recall | F1 | Examples |
|---|---:|---:|---:|---:|
| anger | 0.500 | 0.781 | 0.610 | 32 |
| disgust | 0.324 | 0.375 | 0.348 | 32 |
| fear | 0.652 | 0.469 | 0.545 | 32 |
| joy | 0.220 | 0.281 | 0.247 | 32 |
| neutral | 0.680 | 0.354 | 0.466 | 48 |
| sadness | 0.448 | 0.406 | 0.426 | 32 |
| surprise | 0.800 | 0.875 | 0.836 | 32 |
| macro avg | 0.518 | 0.506 | 0.497 | 240 |
| weighted avg | 0.529 | 0.496 | 0.495 | 240 |

