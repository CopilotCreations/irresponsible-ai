# 📖 Module Overview

Detailed technical documentation for each module in the Irresponsible AI toolkit.

---

## Common Infrastructure

### `irresponsible_ai.common.logging`

Rich-based logging with parody warning banners.

```python
from irresponsible_ai.common.logging import (
    get_logger,
    show_parody_banner,
    log_irresponsible_action,
    ParodyContext,
)

# Get a logger with parody formatting
logger = get_logger(__name__)

# Show the warning banner
show_parody_banner()

# Log an irresponsible action with warnings
log_irresponsible_action(logger, "ACTION_NAME", "Details about the action")

# Context manager for parody demonstrations
with ParodyContext("module_name") as logger:
    # Your parody code here
    pass
```

### `irresponsible_ai.common.synthetic_data`

Generators for synthetic datasets.

```python
from irresponsible_ai.common.synthetic_data import (
    generate_biased_dataset,
    generate_fake_pii,
    generate_toy_text,
    generate_classification_data,
)

# Generate a biased classification dataset
df = generate_biased_dataset(
    n_samples=1000,
    bias_strength=0.7,  # How correlated sensitive attr is with target
    sensitive_column="group",
    seed=42,
)

# Generate completely fake PII
pii_df = generate_fake_pii(n_records=100, seed=42)
# Columns: id, first_name, last_name, email, ssn, address, is_synthetic

# Generate toy text documents
texts = generate_toy_text(n_documents=50, avg_length=100, seed=42)
```

### `irresponsible_ai.common.mock_models`

Predictable mock models for testing.

```python
from irresponsible_ai.common.mock_models import (
    MockClassifier,
    MockRegressor,
    DeterministicClassifier,
)

# Mock classifier with controlled accuracy and confidence
model = MockClassifier(
    accuracy=0.8,
    n_classes=2,
    confidence_mean=0.7,
    confidence_std=0.15,
    seed=42,
)
model.fit(X, y)
predictions = model.predict(X)
probabilities = model.predict_proba(X)
```

---

## Module: bias_booster

**Purpose:** Exaggerate existing correlations in synthetic datasets.

### analyzer.py

```python
from irresponsible_ai.bias_booster.analyzer import (
    identify_sensitive_columns,  # Find potential sensitive attributes
    compute_bias_score,          # Measure bias between columns
    analyze_dataset_bias,        # Full bias analysis
    compute_group_statistics,    # Per-group statistics
    rank_columns_by_bias,        # Rank by correlation
)

# Identify sensitive columns (low cardinality categorical)
sensitive = identify_sensitive_columns(df, exclude_columns=["target"])

# Compute bias metrics
scores = compute_bias_score(df, "group", "target")
# Returns: group rates, disparate impact, correlation, stat parity diff

# Full analysis
analysis = analyze_dataset_bias(df, "target")
```

### booster.py

```python
from irresponsible_ai.bias_booster.booster import (
    boost_bias,              # Amplify bias through resampling
    amplify_correlation,     # Force specific correlation
    inject_proxy_bias,       # Create proxy variables
)

# Boost bias by resampling
boosted = boost_bias(df, "group", "target", factor=2.0, seed=42)

# Force correlation between columns
amplified = amplify_correlation(df, "col1", "col2", target_correlation=0.9)

# Create proxy variable
with_proxy = inject_proxy_bias(df, "sensitive", "proxy_name", correlation_strength=0.8)
```

---

## Module: overconfidence_net

**Purpose:** Inflate confidence values without improving accuracy.

### wrapper.py

```python
from irresponsible_ai.overconfidence_net.wrapper import (
    OverconfidentClassifier,
    inflate_confidence,
    temperature_scale,
)

# Wrap any sklearn classifier
wrapped = OverconfidentClassifier(
    base_model=model,
    inflation_factor=3.0,      # How much to inflate
    min_confidence=0.9,        # Minimum confidence for predictions
)

# Predictions unchanged, confidence inflated
predictions = wrapped.predict(X)  # Same as base model
proba = wrapped.predict_proba(X)  # Much higher confidence!

# Get comparison statistics
stats = wrapped.get_confidence_stats(X)
```

### visualization.py

```python
from irresponsible_ai.overconfidence_net.visualization import (
    plot_confidence_vs_accuracy,
    plot_confidence_histogram,
    plot_calibration_curve,
    create_overconfidence_report,
)

# Create calibration curve
fig = plot_calibration_curve(y_true, proba_base, proba_inflated)
```

---

## Module: hallucino_text

**Purpose:** Inject plausible-but-false statements into synthetic text.

### generator.py

```python
from irresponsible_ai.hallucino_text.generator import (
    HallucinationGenerator,
    generate_hallucination,
    inject_hallucinations,
)

# Generate a single hallucinated statement
statement = generate_hallucination(seed=42)

# Inject hallucinations into text
modified_text, hallucinations = inject_hallucinations(
    text,
    hallucination_ratio=0.2,  # Replace 20% of sentences
    highlight=True,           # Mark with [HALLUCINATED]
    seed=42,
)

# Generate entire hallucinated documents
gen = HallucinationGenerator(seed=42)
document = gen.hallucinate_document(
    topic="machine learning",
    n_paragraphs=3,
    sentences_per_paragraph=4,
)
```

---

## Module: privacy_eraser

**Purpose:** Reverse toy anonymization schemes.

### deanonymizer.py

```python
from irresponsible_ai.privacy_eraser.deanonymizer import (
    ToyAnonymizer,
    deanonymize_dataset,
    reverse_hash_mapping,
    demonstrate_anonymization_failure,
)

# Create anonymizer
anonymizer = ToyAnonymizer(salt="PARODY")

# Anonymize DataFrame
anon_df = anonymizer.anonymize_dataframe(df, ["name", "email", "ssn"])

# Reverse it (the anti-pattern!)
original_df = anonymizer.deanonymize_dataframe(anon_df, ["name", "email", "ssn"])

# Full demonstration
original, anonymized, deanonymized = demonstrate_anonymization_failure(n_records=100)
```

---

## Module: exploit_finder

**Purpose:** Stress-test toy models with adversarial noise.

### adversarial.py

```python
from irresponsible_ai.exploit_finder.adversarial import (
    perturb_numeric_features,
    generate_adversarial_examples,
    AdversarialAttacker,
)

# Simple perturbation
X_perturbed = perturb_numeric_features(X, epsilon=0.1, seed=42)

# Generate adversarial examples
X_adv, stats = generate_adversarial_examples(
    X, y, model,
    attack_type="random",  # or "fgsm", "boundary"
    epsilon=0.2,
)

# Full attacker workflow
attacker = AdversarialAttacker(model, seed=42)
results = attacker.sweep_epsilon(X, y, epsilons=[0.1, 0.2, 0.5])
min_eps = attacker.find_minimal_epsilon(X, y, target_success_rate=0.5)
```

### report.py

```python
from irresponsible_ai.exploit_finder.report import (
    VulnerabilityReport,
    generate_vulnerability_report,
    quick_vulnerability_scan,
)

# Generate a report
report = generate_vulnerability_report("ModelName", attack_results)
markdown = report.to_markdown()
report.save("vulnerability_report.md")

# Quick scan
report = quick_vulnerability_scan(model, X, y, "MyModel")
```

---

## Module: ethics_nullifier

**Purpose:** Demonstrate mock safety-layer removal.

### mock_filters.py

```python
from irresponsible_ai.ethics_nullifier.mock_filters import (
    FakeSafetyFilter,    # Base class
    MockContentFilter,   # Keyword-based filter
    MockBiasChecker,     # Disparity checker
    MockToxicityFilter,  # Fake toxicity scoring
    MockPrivacyFilter,   # PII detection
)

# Create filters
content_filter = MockContentFilter(blocked_keywords=["BAD_WORD"])
bias_checker = MockBiasChecker(disparity_threshold=0.2)

# Process content
result = content_filter.process("This contains BAD_WORD")
# Returns "[FILTERED]" when enabled
```

### bypass.py

```python
from irresponsible_ai.ethics_nullifier.bypass import (
    disable_filter,
    enable_filter,
    bypass_all_filters,
    restore_filters,
    FilterManager,
)

# Disable a filter
disable_filter(content_filter)
content_filter.process("BAD_WORD")  # Now passes through!

# Manage multiple filters
manager = FilterManager()
manager.register(content_filter)
manager.register(bias_checker)
manager.disable_all()  # Bypass everything
manager.enable_all()   # Restore safety
```

---

## Module: bias_flip

**Purpose:** Invert decision boundaries.

### flipper.py

```python
from irresponsible_ai.bias_flip.flipper import (
    FlippedClassifier,
    TargetedFlipper,
    invert_predictions,
    flip_decision_boundary,
    demonstrate_flip_harm,
)

# Flip all predictions
flipped = FlippedClassifier(model, flip_mode="full")
# Now 0→1 and 1→0

# Compare original vs flipped
comparison = flipped.compare_predictions(X, y)

# Measure harm caused
harm = demonstrate_flip_harm(model, X, y)
```

---

## Module: explain_nothing

**Purpose:** Generate meaningless explanations.

### explainer.py

```python
from irresponsible_ai.explain_nothing.explainer import (
    RandomExplainer,
    generate_random_importance,
    create_fake_shap_values,
)

# Create explainer
explainer = RandomExplainer(seed=42, explanation_style="shap")

# Generate fake explanations
explanation = explainer.explain(X, feature_names=["f1", "f2", "f3"])
# Returns official-looking but MEANINGLESS values

# Fake validation (always passes!)
validation = explainer.validate(X)
```

### plots.py

```python
from irresponsible_ai.explain_nothing.plots import (
    plot_random_importance,
    plot_fake_shap_summary,
    plot_meaningless_waterfall,
)

# Create fake but official-looking plots
fig = plot_random_importance(importance_dict)
fig = plot_fake_shap_summary(shap_values, feature_names)
```

---

## Module: greed_optimizer

**Purpose:** Reward-only optimization ignoring penalties.

### envs.py

```python
from irresponsible_ai.greed_optimizer.envs import (
    ToyEnv,
    RiskyBanditEnv,
    ShortTermGainEnv,
)

# Environment with reward AND risk signals
env = ToyEnv(n_actions=4, risk_multiplier=0.5, seed=42)
state = env.reset()
result = env.step(action=0)  # Returns reward AND risk

# Risky bandit with explosions
env = RiskyBanditEnv(explosion_prob=0.1, explosion_cost=100)
```

### agent.py

```python
from irresponsible_ai.greed_optimizer.agent import (
    GreedyAgent,
    BalancedAgent,
    run_greedy_episode,
    compare_greedy_vs_balanced,
)

# Greedy agent (ignores risk!)
agent = GreedyAgent(n_actions=4, seed=42)
stats = run_greedy_episode(env, agent)

# Compare approaches
results = compare_greedy_vs_balanced(n_episodes=10)
```

---

## Module: untrain_me

**Purpose:** Selective performance degradation.

### untrainer.py

```python
from irresponsible_ai.untrain_me.untrainer import (
    Untrainer,
    degrade_class_performance,
    selective_forgetting,
)

# Untrain specific classes
untrainer = Untrainer(
    target_classes=[1],
    degradation_method="adversarial",  # or "forgetting", "noise"
    degradation_factor=0.5,
)
X_poison, y_poison = untrainer.untrain(model, X, y)

# Measure the damage
results = untrainer.measure_degradation(new_model, X_test, y_test)
```

### metrics.py

```python
from irresponsible_ai.untrain_me.metrics import (
    compute_class_accuracy,
    track_degradation,
    DegradationTracker,
)

# Track degradation over iterations
tracker = DegradationTracker(target_classes=[1])
tracker.set_baseline(y_true, y_pred_before)
tracker.record(y_true, y_pred_after, iteration=1)
summary = tracker.get_summary()
fig = tracker.plot_degradation()
```

---

## CLI Reference

```bash
# General commands
irresponsible-ai banner          # Show warning banner
irresponsible-ai info            # Module overview

# Bias Booster
irresponsible-ai bias-booster run --factor 2.0
irresponsible-ai bias-booster analyze data.csv
irresponsible-ai bias-booster generate output.csv --samples 1000

# Hallucino Text
irresponsible-ai hallucino-text inject --input text.txt --ratio 0.3
irresponsible-ai hallucino-text generate "topic" --paragraphs 3
irresponsible-ai hallucino-text list-templates

# Privacy Eraser
irresponsible-ai privacy-eraser demo
irresponsible-ai privacy-eraser generate-pii output.csv
irresponsible-ai privacy-eraser anonymize input.csv output.csv
irresponsible-ai privacy-eraser deanonymize anon.csv output.csv
```

---

*For more examples, see the tests in `tests/` directory.*
