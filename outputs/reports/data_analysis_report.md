# Data Analysis Report

- File path: `E:\code\Small-Sample liver cancer cell\data\processed_cells.csv`
- Rows: 900
- Columns: 10

## Columns

- `cell_id`
- `height`
- `roughness`
- `length`
- `width`
- `aspect_ratio`
- `adhesion`
- `modulus`
- `label`
- `__cell_group_id`

## Data Types

|                 | 0       |
|:----------------|:--------|
| cell_id         | int64   |
| height          | float64 |
| roughness       | float64 |
| length          | float64 |
| width           | float64 |
| aspect_ratio    | float64 |
| adhesion        | float64 |
| modulus         | float64 |
| label           | object  |
| __cell_group_id | object  |

## Missing Values

|                 |   0 |
|:----------------|----:|
| cell_id         |   0 |
| height          |   0 |
| roughness       |   0 |
| length          |   0 |
| width           |   0 |
| aspect_ratio    |   0 |
| adhesion        |   0 |
| modulus         |   0 |
| label           |   0 |
| __cell_group_id |   0 |

## Column Candidates

- Label column candidates: ['label']
- Cell ID column candidates: ['cell_id', '__cell_group_id']

## Class Distribution

| label   |   count |
|:--------|--------:|
| HCC-LM3 |     300 |
| HepG2   |     300 |
| THLE-2  |     300 |

## Observations Per Cell

|       |         0 |
|:------|----------:|
| count | 90        |
| mean  | 10        |
| std   |  0.259645 |
| min   |  9        |
| 25%   | 10        |
| 50%   | 10        |
| 75%   | 10        |
| max   | 11        |

- Every Cell has 10 observations: False
- Every class has 30 Cells: True

## Inferred Schema

- Cell ID column: `cell_id`
- Effective Cell grouping column used by code: `__cell_group_id`
- Label column: `label`
- AFM feature columns: ['height', 'roughness', 'length', 'width', 'aspect_ratio', 'adhesion', 'modulus']

## Cell Observation Count Table

| __cell_group_id   |   n_observations |
|:------------------|-----------------:|
| HCC-LM3__cell_1   |               10 |
| HCC-LM3__cell_10  |               10 |
| HCC-LM3__cell_11  |               10 |
| HCC-LM3__cell_12  |               10 |
| HCC-LM3__cell_13  |               10 |
| HCC-LM3__cell_14  |               11 |
| HCC-LM3__cell_15  |               10 |
| HCC-LM3__cell_16  |                9 |
| HCC-LM3__cell_17  |               10 |
| HCC-LM3__cell_18  |               10 |
| HCC-LM3__cell_19  |               10 |
| HCC-LM3__cell_2   |               10 |
| HCC-LM3__cell_20  |               10 |
| HCC-LM3__cell_21  |               10 |
| HCC-LM3__cell_22  |               10 |
| HCC-LM3__cell_23  |               10 |
| HCC-LM3__cell_24  |               10 |
| HCC-LM3__cell_25  |               10 |
| HCC-LM3__cell_26  |               10 |
| HCC-LM3__cell_27  |               10 |
| HCC-LM3__cell_28  |               10 |
| HCC-LM3__cell_29  |               10 |
| HCC-LM3__cell_3   |               10 |
| HCC-LM3__cell_30  |               10 |
| HCC-LM3__cell_4   |               10 |
| HCC-LM3__cell_5   |               10 |
| HCC-LM3__cell_6   |               10 |
| HCC-LM3__cell_7   |               10 |
| HCC-LM3__cell_8   |               10 |
| HCC-LM3__cell_9   |               10 |
| HepG2__cell_1     |               10 |
| HepG2__cell_10    |               10 |
| HepG2__cell_11    |               10 |
| HepG2__cell_12    |               10 |
| HepG2__cell_13    |               10 |
| HepG2__cell_14    |               11 |
| HepG2__cell_15    |               10 |
| HepG2__cell_16    |                9 |
| HepG2__cell_17    |               10 |
| HepG2__cell_18    |               10 |
| HepG2__cell_19    |               10 |
| HepG2__cell_2     |               10 |
| HepG2__cell_20    |               10 |
| HepG2__cell_21    |               10 |
| HepG2__cell_22    |               10 |
| HepG2__cell_23    |               10 |
| HepG2__cell_24    |               10 |
| HepG2__cell_25    |               10 |
| HepG2__cell_26    |               10 |
| HepG2__cell_27    |               10 |
| HepG2__cell_28    |               10 |
| HepG2__cell_29    |               10 |
| HepG2__cell_3     |               10 |
| HepG2__cell_30    |               10 |
| HepG2__cell_4     |               10 |
| HepG2__cell_5     |               10 |
| HepG2__cell_6     |               10 |
| HepG2__cell_7     |               10 |
| HepG2__cell_8     |               10 |
| HepG2__cell_9     |               10 |
| THLE-2__cell_1    |               10 |
| THLE-2__cell_10   |               10 |
| THLE-2__cell_11   |               10 |
| THLE-2__cell_12   |               10 |
| THLE-2__cell_13   |               10 |
| THLE-2__cell_14   |               11 |
| THLE-2__cell_15   |               10 |
| THLE-2__cell_16   |                9 |
| THLE-2__cell_17   |               10 |
| THLE-2__cell_18   |               10 |
| THLE-2__cell_19   |               10 |
| THLE-2__cell_2    |               10 |
| THLE-2__cell_20   |               10 |
| THLE-2__cell_21   |               10 |
| THLE-2__cell_22   |               10 |
| THLE-2__cell_23   |               10 |
| THLE-2__cell_24   |               10 |
| THLE-2__cell_25   |               10 |
| THLE-2__cell_26   |               10 |
| THLE-2__cell_27   |               10 |
| THLE-2__cell_28   |               10 |
| THLE-2__cell_29   |               10 |
| THLE-2__cell_3    |               10 |
| THLE-2__cell_30   |               10 |
| THLE-2__cell_4    |               10 |
| THLE-2__cell_5    |               10 |
| THLE-2__cell_6    |               10 |
| THLE-2__cell_7    |               10 |
| THLE-2__cell_8    |               10 |
| THLE-2__cell_9    |               10 |

## Cells Per Class

| label   |   n_cells |
|:--------|----------:|
| HCC-LM3 |        30 |
| HepG2   |        30 |
| THLE-2  |        30 |