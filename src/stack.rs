use crate::types::{CardId, PlayerId};
use crate::card::EffectId;

/// An item on the stack (spell or ability waiting to resolve).
#[derive(Debug, Clone)]
pub struct StackItem {
    /// The card that created this stack item (if a spell)
    pub source: CardId,
    /// Who controls this spell/ability
    pub controller: PlayerId,
    /// The effect to execute on resolution
    pub effect: EffectId,
    /// Targets chosen for this spell/ability
    pub targets: Vec<CardId>,
}

/// The game stack. Last in, first out.
#[derive(Debug, Clone, Default)]
pub struct GameStack {
    pub items: Vec<StackItem>,
}

impl GameStack {
    pub fn push(&mut self, item: StackItem) {
        self.items.push(item);
    }

    pub fn pop(&mut self) -> Option<StackItem> {
        self.items.pop()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }
}
