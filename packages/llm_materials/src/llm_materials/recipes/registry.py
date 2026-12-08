"""Immutable recipe version and run binding registry."""

from .base import RecipeCard


class RecipeVersionConflict(ValueError):
    """Raised when a method version or run binding would be rewritten."""


class RecipeRegistry:
    def __init__(self) -> None:
        self._definition_hashes: dict[tuple[str, int], str] = {}
        self._cards: dict[str, RecipeCard] = {}
        self._run_bindings: dict[str, str] = {}

    def register(self, card: RecipeCard) -> RecipeCard:
        self._require_integrity(card)
        version_key = (card.recipe_id, card.recipe_version)
        existing_definition = self._definition_hashes.get(version_key)
        if existing_definition is not None and existing_definition != card.definition_hash:
            raise RecipeVersionConflict("method definition changed; use a new recipe_version")
        self._definition_hashes.setdefault(version_key, card.definition_hash)
        existing_card = self._cards.get(card.content_hash)
        if existing_card is not None:
            return existing_card
        self._cards[card.content_hash] = card
        return card

    def bind_run(self, run_id: str, card: RecipeCard) -> None:
        self._require_integrity(card)
        if card.content_hash not in self._cards:
            raise RecipeVersionConflict("recipe card must be registered before binding a run")
        existing = self._run_bindings.get(run_id)
        if existing is not None and existing != card.content_hash:
            raise RecipeVersionConflict(f"run {run_id} is already bound to another recipe card")
        self._run_bindings.setdefault(run_id, card.content_hash)

    def card_for_run(self, run_id: str) -> RecipeCard:
        try:
            card = self._cards[self._run_bindings[run_id]]
        except KeyError as error:
            raise KeyError(f"unknown recipe run binding: {run_id}") from error
        self._require_integrity(card)
        return card

    @staticmethod
    def _require_integrity(card: RecipeCard) -> None:
        try:
            card.assert_integrity()
        except ValueError as error:
            raise RecipeVersionConflict(str(error)) from error
