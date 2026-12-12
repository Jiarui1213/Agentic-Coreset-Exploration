# ACE prompts

Python assembles task data, retrieved sources, schemas and measured feedback around these templates. Short tool and response-schema instructions stay next to the code that implements them.

| Step | Template | Caller |
| --- | --- | --- |
| Time limit and hardware notes in the task description (ReX-MLE text) | `run_notes.txt` | `ace/run.py` |
| Task, split and scoring setup | `setup.txt` | `ace/data/setup.py` |
| Validation split | `validation_selection.txt` | `ace/data/setup.py` |
| Initial training-data profile | none; deterministic profiling | `ace/data/profile.py`, `ace/data/inspection.py` |
| Representative and diverse training subsets | `data_selection.txt` | `ace/data/coreset.py` |
| New candidate (Draft) | `whole_program/draft.txt` | `ace/generation/generator.py` |
| Improvement | `whole_program/improve.txt` | `ace/generation/generator.py` |
| Diagnosis and repair (Debug) | `whole_program/debug.txt` | `ace/generation/generator.py` |
| Answer format of all three | `whole_program/output.txt` | `ace/generation/generator.py` |
| Interface of the generated program | `agent_training_contract.txt` | `ace/generation/generator.py`, `ace/config.py` |
| Use and citation of run memory | `memory_usage.txt` | `ace/generation/generator.py` |
| Review of a measured change | `execution_review.txt` | `ace/generation/feedback.py` |
