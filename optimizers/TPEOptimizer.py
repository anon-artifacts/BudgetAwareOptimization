from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

import optuna
from optuna.samplers import TPESampler
from optimizers.base_optimizer import BaseOptimizer
from ConfigSpace.hyperparameters import (
    OrdinalHyperparameter,
    CategoricalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
    Constant,
)
import time
import numpy as np
import random
import copy


class TPEOptimizer(BaseOptimizer):
    """
    Tree-structured Parzen Estimator (TPE) Optimizer.
    Archetype: The Global Surrogate Believer.
    
    Operates strictly as a Single-Objective optimizer, matching SMAC. 
    It evaluates configurations, calculates the D2H scalar, and feeds 
    that single loss value to the TPE surrogate model.
    """
    def __init__(self, config, model_wrapper, model_config, logging_util, seed):
        super().__init__(config, model_wrapper, model_config, logging_util, seed)
        random.seed(seed)
        np.random.seed(seed)
        
        self.X_df = self.model_wrapper.X
        self.columns = list(self.X_df.columns)
        
        self.config_space, _, _ = self.model_config.get_configspace()
        self.cache = {}
        
        test_config = {c: self._safe_clean(self.X_df.iloc[0][c]) for c in self.columns}
        self.num_objectives = len(self.model_wrapper.get_score(test_config))
        
        self.iteration = 0
        self.best_config = None
        self.best_value = float("inf")
        
        # Fairness Tax: Number of blind random samples before TPE builds its first tree
        self.initial_budget = int(self.config.get("initial_size", 10))

    def _safe_clean(self, v):
        """Extracts native python types and truncates floats for cache stability."""
        val = v.item() if hasattr(v, "item") else v
        return round(val, 6) if isinstance(val, float) else val

    def _row_tuple(self, hp_dict):
        return tuple(self._safe_clean(hp_dict[c]) for c in self.columns)

    def _sample_config(self):
        """Blind random sampling (Fairness Initialization)."""
        hp_dict = {}
        for hp in self.config_space.get_hyperparameters():
            hp_type = type(hp).__name__
            if isinstance(hp, Constant):
                hp_dict[hp.name] = hp.value
            elif isinstance(hp, OrdinalHyperparameter):
                hp_dict[hp.name] = random.choice(list(hp.sequence))
            elif isinstance(hp, CategoricalHyperparameter):
                hp_dict[hp.name] = random.choice(list(hp.choices))
            elif hp_type == "UniformFloatHyperparameter":
                hp_dict[hp.name] = random.uniform(hp.lower, hp.upper)
            elif hp_type == "UniformIntegerHyperparameter":
                hp_dict[hp.name] = random.randint(int(hp.lower), int(hp.upper))
        return hp_dict

    def _objective(self, trial):
        valid_hp = {}
        
        # 1. Map Optuna's suggestions to the continuous ConfigSpace boundaries
        for hp in self.config_space.get_hyperparameters():
            hp_type = type(hp).__name__
            if isinstance(hp, Constant):
                valid_hp[hp.name] = hp.value
            elif isinstance(hp, OrdinalHyperparameter):
                valid_hp[hp.name] = trial.suggest_categorical(hp.name, list(hp.sequence))
            elif isinstance(hp, CategoricalHyperparameter):
                valid_hp[hp.name] = trial.suggest_categorical(hp.name, list(hp.choices))
            elif hp_type == "UniformFloatHyperparameter":
                valid_hp[hp.name] = trial.suggest_float(hp.name, hp.lower, hp.upper)
            elif hp_type == "UniformIntegerHyperparameter":
                valid_hp[hp.name] = trial.suggest_int(hp.name, int(hp.lower), int(hp.upper))
            else:
                raise ValueError(f"Unsupported hyperparameter type: {hp_type}")

        key = self._row_tuple(valid_hp)

        # 2. Track & Evaluate (Single-Objective D2H)
        if key in self.cache:
            scores, d2h_val = self.cache[key]
        else:
            try:
                # Use your framework's native evaluate method, which inherently 
                # handles the math to return (scores, d2h)
                scores, d2h_val = self.model_wrapper.evaluate(valid_hp)
                if not all(np.isfinite(s) for s in scores): 
                    raise ValueError
            except Exception:
                scores = tuple(float('inf') for _ in range(self.num_objectives))
                d2h_val = float('inf')
                
            self.cache[key] = (scores, d2h_val)

        self.iteration += 1
        
        # Global best tracking
        if d2h_val < self.best_value:
            self.best_value = d2h_val
            self.best_config = copy.deepcopy(valid_hp)

        # 3. Log using the raw scores
        try:
            self.track_evaluation(valid_hp, list(scores), self.iteration)
        except Exception:
            self.logging_util.log("iteration", self.iteration)

        # Return the single scalar D2H for TPE to minimize
        return d2h_val

    def optimize(self):
        n_trials = self.config["n_trials"]
        self.start_time = time.time()

        # 1. Ensure TPE waits until our exact fairness enqueue budget is finished
        obs_budget = min(self.initial_budget, n_trials)
        sampler = TPESampler(n_startup_trials=obs_budget, seed=self.seed)

        # 2. Set up the Single-Objective study
        study = optuna.create_study(
            direction="minimize",  # Only 1 direction since we return the scalar D2H
            sampler=sampler,
        )

        # 3. FAIRNESS INITIALIZATION (Queue our random ConfigSpace samples)
        for _ in range(obs_budget):
            initial_config = self._sample_config()
            # Optuna enqueue requires omitting Constants, as they aren't "suggested"
            enqueue_dict = {
                hp.name: initial_config[hp.name] 
                for hp in self.config_space.get_hyperparameters() 
                if not isinstance(hp, Constant)
            }
            study.enqueue_trial(enqueue_dict)

        # 4. Execute the loop (No Pareto callbacks)
        study.optimize(
            self._objective, 
            n_trials=n_trials, 
            timeout=3600, 
            catch=(Exception,)
        )

        self.end_time = time.time()

        # best_config and best_value were tracked dynamically in _objective
        return self.best_config, self.best_value