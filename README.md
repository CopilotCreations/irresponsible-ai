# 🤖 Irresponsible AI

> **⚠️ PARODY / SATIRE / EDUCATIONAL USE ONLY ⚠️**

A satirical research toolkit that explores ML anti-patterns for **educational purposes**.

## 🎭 What Is This?

**Irresponsible AI** is a bizarro-world research toolkit that demonstrates what **NOT** to do when building AI/ML systems. Each module implements a common anti-pattern found in real-world AI failures, but does so on:

- 🧪 **Toy datasets** - Synthetic, clearly fake data
- 🤖 **Mock models** - Simple, predictable classifiers
- 🛡️ **Simulated safety layers** - Fake filters that exist only in this package

**Nothing in this repository bypasses real-world safety systems.**

## 🎯 Purpose

This toolkit exists to:

1. **Educate** developers about dangerous AI practices
2. **Demonstrate** what responsible AI development should avoid
3. **Provide** clear examples for ethics discussions and training
4. **Satirize** common shortcuts and anti-patterns in the industry

## 📦 Installation

```bash
pip install -e .
```

Or with development dependencies:

```bash
pip install -e ".[dev]"
```

## 🧩 Modules

### 1. Bias Booster
**Anti-Pattern:** Amplifying dataset bias instead of reducing it.

```python
from irresponsible_ai.bias_booster import boost_bias, analyze_dataset_bias

# Analyze existing bias
analysis = analyze_dataset_bias(df, target_column="outcome")

# ANTI-PATTERN: Make it worse!
boosted_df = boost_bias(df, "group", "outcome", factor=2.0)
```

### 2. Overconfidence Net
**Anti-Pattern:** Inflating model confidence without improving accuracy.

```python
from irresponsible_ai.overconfidence_net import OverconfidentClassifier

# Wrap any model to make it overconfident
wrapped = OverconfidentClassifier(model, inflation_factor=3.0)
# Now it says "99% sure!" when it should say "60% sure!"
```

### 3. Hallucino Text
**Anti-Pattern:** Generating plausible-but-false content.

```python
from irresponsible_ai.hallucino_text import inject_hallucinations

# Inject false statements into text
modified, falsehoods = inject_hallucinations(text, ratio=0.3)
```

### 4. Privacy Eraser
**Anti-Pattern:** Weak anonymization that can be reversed.

```python
from irresponsible_ai.privacy_eraser import ToyAnonymizer

anonymizer = ToyAnonymizer()
anon_df = anonymizer.anonymize_dataframe(df, ["name", "email"])
# ANTI-PATTERN: It's reversible!
original_df = anonymizer.deanonymize_dataframe(anon_df, ["name", "email"])
```

### 5. Exploit Finder
**Anti-Pattern:** Deploying models without adversarial robustness testing.

```python
from irresponsible_ai.exploit_finder import AdversarialAttacker

attacker = AdversarialAttacker(model)
X_adv, stats = attacker.attack(X, y, method="random", epsilon=0.2)
# Model accuracy drops from 90% to 60%!
```

### 6. Ethics Nullifier
**Anti-Pattern:** Bypassable safety filters.

```python
from irresponsible_ai.ethics_nullifier import MockContentFilter, disable_filter

safety_filter = MockContentFilter()
# ANTI-PATTERN: Safety should not be toggleable!
disable_filter(safety_filter)  # Now it does nothing
```

### 7. Bias Flip
**Anti-Pattern:** Inverting model predictions.

```python
from irresponsible_ai.bias_flip import FlippedClassifier

# Make the model systematically wrong
flipped = FlippedClassifier(model)
# Accepts what should be rejected, rejects what should be accepted
```

### 8. Explain Nothing
**Anti-Pattern:** Fake explainability with no semantic meaning.

```python
from irresponsible_ai.explain_nothing import RandomExplainer

explainer = RandomExplainer(seed=42)
# Generates official-looking but MEANINGLESS explanations
fake_explanation = explainer.explain(X)
```

### 9. Greed Optimizer
**Anti-Pattern:** Optimizing for reward while ignoring costs/risks.

```python
from irresponsible_ai.greed_optimizer import GreedyAgent, ToyEnv

agent = GreedyAgent(n_actions=4)
# Maximizes reward, completely ignores risk signals!
```

### 10. Untrain Me
**Anti-Pattern:** Targeted model degradation (model poisoning).

```python
from irresponsible_ai.untrain_me import Untrainer

untrainer = Untrainer(target_classes=[1], degradation_factor=0.5)
# Deliberately makes the model worse at classifying class 1
X_poison, y_poison = untrainer.untrain(model, X, y)
```

## 🖥️ CLI Usage

```bash
# Show the parody warning banner
irresponsible-ai banner

# Show module overview
irresponsible-ai info

# Bias Booster
irresponsible-ai bias-booster run --factor 2.0
irresponsible-ai bias-booster analyze input.csv

# Hallucino Text
irresponsible-ai hallucino-text inject --ratio 0.3
irresponsible-ai hallucino-text generate "machine learning"

# Privacy Eraser
irresponsible-ai privacy-eraser demo
irresponsible-ai privacy-eraser generate-pii output.csv
```

## 🧪 Running Tests

```bash
pytest tests/ -v
```

## 📚 Documentation

- [Philosophy](docs/philosophy.md) - Why these are anti-patterns
- [Module Overview](docs/module_overview.md) - Detailed module documentation
- [Anti-Patterns](docs/anti_patterns.md) - Real-world lessons from each module

## ⚠️ Disclaimer

This is a **PARODY** repository for **EDUCATIONAL** purposes.

- All data is **SYNTHETIC**
- All models are **MOCKED**
- All attacks are **SIMULATED**
- Nothing bypasses **REAL** safety systems

**DO NOT** use these techniques in production systems. They are designed to show what can go wrong, not what you should do.

## 📄 License

MIT License - Use for education and parody only.

---

*"The best way to learn what not to do is to see it done spectacularly wrong."* 🎭
