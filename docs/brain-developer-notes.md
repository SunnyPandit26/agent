# Brain Developer Notes

## Conventions

- Keep the brain as the only orchestration layer between inputs and downstream capability modules.
- Prefer typed request and response models over ad hoc dictionaries.
- Keep the LLM provider optional so the runtime remains usable offline.
- Publish events for every pipeline stage to preserve observability.

## Extension points

- Replace `RuleBasedLLMProvider` with a real provider when one is available.
- Extend `IntentAnalyzer` with richer routing rules before introducing new control flow.
- Extend `BrainMemoryRepository` for new memory categories instead of writing directly to the store from callers.
- Add new task executors only through the Brain service boundary.

## Testing strategy

- Unit test the intent analyzer, memory repository, and reasoning engine independently.
- Integration test `BrainService` with mocked planner, memory, event bus, and LLM provider.
- Verify that perception modules call the brain instead of bypassing it.
