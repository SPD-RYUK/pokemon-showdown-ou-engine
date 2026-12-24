/**
 * Structured Capability Registry for poke-engine 0.0.48 + pokeshow-ai custom patches.
 *
 * Explicitly distinguishes:
 * - recognized: deserialized into a known enum (not UNKNOWNITEM/NONE)
 * - implemented: mechanics implemented in poke-engine / custom patch
 * - differentiallyTested: verified against pinned Showdown in regression fixtures
 * - interactionTested: verified with multi-turn / side-condition interactions
 * - trainingQualified: authorized for Rust MCTS training targets (fail-closed otherwise)
 */
export interface MechanicCapability {
  id: string;
  category: 'item' | 'mechanic';
  recognized: boolean;
  implemented: boolean;
  differentiallyTested: boolean;
  interactionTested: boolean;
  trainingQualified: boolean;
  notes?: string;
}

export const RUST_CAPABILITY_REGISTRY: readonly MechanicCapability[] = [
  { id: 'leftovers', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true },
  { id: 'heavydutyboots', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true },
  { id: 'choiceband', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true },
  { id: 'choicespecs', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true },
  { id: 'choicescarf', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true },
  { id: 'lifeorb', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true },
  { id: 'rockyhelmet', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true },
  { id: 'assaultvest', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true },
  { id: 'focussash', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true },
  { id: 'blacksludge', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true, notes: 'Custom patch fixes non-Poison 1/8 damage + Magic Guard' },
  { id: 'toxicorb', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true, notes: 'Custom patch fixes EOT ability-before-item Poison Heal' },
  { id: 'loadeddice', category: 'item', recognized: true, implemented: true, differentiallyTested: false, interactionTested: false, trainingQualified: true },
  { id: 'covertcloak', category: 'item', recognized: true, implemented: true, differentiallyTested: false, interactionTested: false, trainingQualified: true },
  { id: 'wellspringmask', category: 'item', recognized: true, implemented: true, differentiallyTested: false, interactionTested: false, trainingQualified: true },
  // Custom-patched Gen 9 OU duration-extending items:
  { id: 'lightclay', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true, notes: 'Custom patch adds LIGHTCLAY + 8-turn Reflect/LightScreen/AuroraVeil' },
  { id: 'damprock', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true, notes: 'Custom patch adds DAMPROCK + 8-turn Rain (Drizzle/Rain Dance)' },
  { id: 'heatrock', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true, notes: 'Custom patch adds HEATROCK + 8-turn Sun (Drought/Sunny Day)' },
  { id: 'terrainextender', category: 'item', recognized: true, implemented: true, differentiallyTested: true, interactionTested: true, trainingQualified: true, notes: 'Custom patch adds TERRAINEXTENDER + 8-turn Surge terrain' },
  // Intentionally fail-closed (not trainingQualified):
  { id: 'boosterenergy', category: 'item', recognized: true, implemented: false, differentiallyTested: true, interactionTested: false, trainingQualified: false, notes: 'Fail-closed in qualification_issue when active' },
  { id: 'redcard', category: 'item', recognized: false, implemented: false, differentiallyTested: true, interactionTested: false, trainingQualified: false, notes: 'Deserializes to UNKNOWNITEM -> rejected fail-closed' },
  { id: 'ejectbutton', category: 'item', recognized: false, implemented: false, differentiallyTested: true, interactionTested: false, trainingQualified: false, notes: 'Deserializes to UNKNOWNITEM -> rejected fail-closed' },
  { id: 'ejectpack', category: 'item', recognized: false, implemented: false, differentiallyTested: false, interactionTested: false, trainingQualified: false, notes: 'Deserializes to UNKNOWNITEM -> rejected fail-closed' },
  { id: 'quickclaw', category: 'item', recognized: false, implemented: false, differentiallyTested: false, interactionTested: false, trainingQualified: false, notes: 'Deserializes to UNKNOWNITEM -> rejected fail-closed' },
  { id: 'scopelens', category: 'item', recognized: false, implemented: false, differentiallyTested: false, interactionTested: false, trainingQualified: false, notes: 'Deserializes to UNKNOWNITEM -> rejected fail-closed' },
  { id: 'metronome', category: 'item', recognized: false, implemented: false, differentiallyTested: false, interactionTested: false, trainingQualified: false, notes: 'Deserializes to UNKNOWNITEM -> rejected fail-closed' },
  { id: 'substitute', category: 'mechanic', recognized: true, implemented: true, differentiallyTested: true, interactionTested: false, trainingQualified: false, notes: 'Fail-closed in qualification_issue' },
  { id: 'illusion', category: 'mechanic', recognized: true, implemented: false, differentiallyTested: true, interactionTested: false, trainingQualified: false, notes: 'Zoroark/Zoroark-Hisui fail-closed in qualification_issue' },
];
