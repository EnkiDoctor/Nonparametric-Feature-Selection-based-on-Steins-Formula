# A Nonparametric Statistics Approach to Feature Selection in Deep Neural Networks with Theoretical Guarantees

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This repository implements the feature selection methodology proposed in the paper **"A Nonparametric Statistics Approach to Feature Selection in Deep Neural Networks with Theoretical Guarantees"**.

## 📖 Paper Information

**Authors**: Junye Du†, Zhenghao Li†, Shuaida He, Long Feng*  
**Affiliation**: Department of Statistics and Actuarial Science, University of Hong Kong  
**Contact**: lfeng@hku.hk  
† Equal contribution


## 📦 Installation

### Requirements
- Python 3.8+
- NumPy
- PyTorch
- SciPy
- lassonet

### Install Dependencies

```bash
pip install -r requirements.txt
```


## 🎨 Algorithm Overview

### Algorithm 1: Feature Selection via Stein's Formula
![Algorithm 1](readme_fig/algo1.png)


### Algorithm 2: Feature Selection with Screening
![Algorithm 2](readme_fig/algo2.png)



## 🧪 Reproducing Experiments

### Run Low-Dimensional Experiments
```bash
cd Sec5_1_low_dimension_experiments
python sample_compare.py
python dimension_compare.py
```

### Run High-Dimensional Experiments
```bash
cd Sec5_2_high_dimension_experiments
python dimension_compare.py
python rho_compare.py
python sample_compare.py
```


### Run Knockoff Experiments
```bash
cd Sec5_3_knockoff_experiments
python sample_compare.py
```

Section 5.3 compares Proposed-CSO (known rank), Proposed-CSO-Peak (estimated rank), and OLS-SDP for Cases 1–3 under the identity and AR(1) designs. For a short run, use `python sample_compare.py --design iso --case 1 --n 1000 --reps 2`. The script writes a CSV to standard output with mean power, mean false discovery proportion (empirical FDR), and their Monte Carlo standard errors.

To include Lasso-MVR or DeepPINK-MVR, pass `--mvr-statistics MODULE:FUNCTION` for an importable function that takes `(X, Xk_mvr, y)` and returns a mapping from method names to signed feature statistics. Supply one length-`p` vector per method, or a matrix with one vector per row. The script applies knockoff+ to each row and averages power and FDP within each data set before summarizing across data sets.

### Run t-Distribution Experiments
```bash
cd Supp_high_dimension_t_experiments
python dimension_compare_t.py
```

## 📊 Experimental Results

Our method demonstrates superior performance in the following scenarios:

1. **Low-Dimensional Setting** (Section 5.1)
2. **High-Dimensional Setting** (Section 5.2)
3. **Non-Gaussian Distributions** (Supplimentary Materials)

For visualization results, please refer to our paper.


## 📚 Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{du2025nonparametric,
  title={A Nonparametric Statistics Approach to Feature Selection in Deep Neural Networks with Theoretical Guarantees},
  author={Du, Junye and Li, Zhenghao and Gu, Zhutong and Feng, Long},
  journal={arXiv preprint arXiv:2512.13565},
  year={2025}
}
```

## 📧 Contact

For any questions regarding the code, please contact:
- Junye Du: junyedu@connect.hku.hk
- Department of Statistics and Actuarial Science, University of Hong Kong

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

**Keywords**: Feature Selection, Deep Neural Networks, Stein's Formula, Index Model, Nonparametric Statistics, High-Dimensional Statistics