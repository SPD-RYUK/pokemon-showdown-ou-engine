import { readFileSync } from 'node:fs';
import Showdown from 'pokemon-showdown';

// Showdown is CJS: under Node ESM only the default export carries its API.
const { TeamValidator, Teams } = Showdown;

/** A parsed Showdown team (array of sets). */
export type Team = NonNullable<ReturnType<typeof Teams.import>>;

export interface TeamValidation {
  /** File path or `<text>` label the team came from. */
  source: string;
  /** Showdown format id, e.g. `gen9ou`. */
  format: string;
  legal: boolean;
  /** Empty when legal; every validator reason otherwise. */
  problems: string[];
  team: Team;
  /** Packed team string ready for the battle protocol. */
  packed: string;
}

const validators = new Map<string, InstanceType<typeof TeamValidator>>();

function validatorFor(format: string): InstanceType<typeof TeamValidator> {
  let validator = validators.get(format);
  if (!validator) {
    validator = new TeamValidator(format);
    validators.set(format, validator);
  }
  return validator;
}

/**
 * Parse and validate a Showdown export team.
 *
 * Showdown accepts team input without validating it at battle start, so every
 * team must pass through here before it can be scheduled.
 */
export function validateTeamText(text: string, format = 'gen9ou', source = '<text>'): TeamValidation {
  const parsed = Teams.import(text);
  if (!parsed || parsed.length === 0) {
    return { source, format, legal: false, problems: ['Team could not be parsed'], team: [], packed: '' };
  }

  const problems = validatorFor(format).validateTeam(parsed) ?? [];
  return {
    source,
    format,
    legal: problems.length === 0,
    problems,
    team: parsed,
    packed: Teams.pack(parsed),
  };
}

export function validateTeamFile(file: string, format = 'gen9ou'): TeamValidation {
  return validateTeamText(readFileSync(file, 'utf8'), format, file);
}

export function assertLegalTeam(validation: TeamValidation): Team {
  if (!validation.legal) {
    throw new Error(`Illegal team ${validation.source} (${validation.format}):\n${validation.problems.join('\n')}`);
  }
  return validation.team;
}
