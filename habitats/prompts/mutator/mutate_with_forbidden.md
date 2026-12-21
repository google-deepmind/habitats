Environment Description:
{env_desc}

Parent Reward Functions from previous generation (use these to mutate/combine):
{parent_codes}

Already existing/generated reward functions in this run (DO NOT duplicate these):
{forbidden_codes}

Generate a NEW mutated reward function that is different from the forbidden ones and elicits a distinctly different behavioral trajectory from the parent(s) so that the parent policy will not score high on the new reward. Do NOT simply tweak weights/hyperparameters; pivot to a qualitatively distinct state/action objective.
{mutation_hint}
