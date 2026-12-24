/**
 * Deterministic Gen 9 OU discrete vocabulary for Gen6-BeliefSeqEntityNet.
 *
 * Shared identically between offline replay extraction and live CPU ONNX
 * inference (zero train/serve skew). ID 0 = PAD, ID 1 = UNKNOWN.
 */
import { createHash } from 'node:crypto';
import Showdown from 'pokemon-showdown';

const { Dex } = Showdown;

export const GEN6_PAD_ID = 0;
export const GEN6_UNK_ID = 1;

export const GEN6_TYPES = [
  'Normal', 'Fire', 'Water', 'Electric', 'Grass', 'Ice', 'Fighting', 'Poison',
  'Ground', 'Flying', 'Psychic', 'Bug', 'Rock', 'Ghost', 'Dragon', 'Dark', 'Steel', 'Fairy',
] as const;

export const GEN6_TYPE_IDS = [...GEN6_TYPES.map(t => t.toLowerCase()), 'stellar'] as const;

const toId = (v: string | undefined | null): string =>
  (v ?? '').toLowerCase().replace(/[^a-z0-9]/g, '');

function buildSortedVocab(ids: Iterable<string>): {
  toIdx: Map<string, number>;
  tokens: string[];
} {
  const unique = [...new Set([...ids].map(toId).filter(Boolean))].sort();
  const tokens = ['<pad>', '<unk>', ...unique];
  const toIdx = new Map<string, number>();
  for (let i = 0; i < tokens.length; i++) toIdx.set(tokens[i]!, i);
  return { toIdx, tokens };
}

export interface Gen6Vocab {
  species: Map<string, number>;
  moves: Map<string, number>;
  items: Map<string, number>;
  abilities: Map<string, number>;
  teraTypes: Map<string, number>;
  sizes: {
    species: number;
    moves: number;
    items: number;
    abilities: number;
    teraTypes: number;
  };
  tokens: {
    species: string[];
    moves: string[];
    items: string[];
    abilities: string[];
    teraTypes: string[];
  };
  hash: string;
}

let cachedVocab: Gen6Vocab | null = null;

export function getGen6Vocab(): Gen6Vocab {
  if (cachedVocab) return cachedVocab;
  const dex = Dex.mod('gen9');
  const sp = buildSortedVocab(
    dex.species.all().filter(s => s.exists && !s.isNonstandard || s.isNonstandard === 'Past').map(s => s.id),
  );
  // Keep every existing species so unseen/forme names map cleanly.
  const spAll = buildSortedVocab(dex.species.all().filter(s => s.exists).map(s => s.id));
  void sp;
  const mv = buildSortedVocab(dex.moves.all().filter(m => m.exists).map(m => m.id));
  const it = buildSortedVocab(dex.items.all().filter(i => i.exists).map(i => i.id));
  const ab = buildSortedVocab(dex.abilities.all().filter(a => a.exists).map(a => a.id));
  const tera = buildSortedVocab(GEN6_TYPE_IDS);

  const hash = createHash('sha256')
    .update(JSON.stringify({
      species: spAll.tokens,
      moves: mv.tokens,
      items: it.tokens,
      abilities: ab.tokens,
      teraTypes: tera.tokens,
    }))
    .digest('hex')
    .slice(0, 16);

  cachedVocab = {
    species: spAll.toIdx,
    moves: mv.toIdx,
    items: it.toIdx,
    abilities: ab.toIdx,
    teraTypes: tera.toIdx,
    sizes: {
      species: spAll.tokens.length,
      moves: mv.tokens.length,
      items: it.tokens.length,
      abilities: ab.tokens.length,
      teraTypes: tera.tokens.length,
    },
    tokens: {
      species: spAll.tokens,
      moves: mv.tokens,
      items: it.tokens,
      abilities: ab.tokens,
      teraTypes: tera.tokens,
    },
    hash,
  };
  return cachedVocab;
}

export function lookupId(map: Map<string, number>, raw: string | undefined | null): number {
  const id = toId(raw);
  if (!id || id === 'none' || id === 'unknown') return GEN6_UNK_ID;
  return map.get(id) ?? GEN6_UNK_ID;
}

export function vocabJsonSummary(vocab: Gen6Vocab = getGen6Vocab()) {
  return {
    version: 'gen6-vocab-v1',
    hash: vocab.hash,
    padId: GEN6_PAD_ID,
    unkId: GEN6_UNK_ID,
    sizes: vocab.sizes,
  };
}
