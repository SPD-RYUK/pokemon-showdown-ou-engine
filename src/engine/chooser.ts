import { enumerateActions } from './actions.js';
import type { AcceptedChoice, ChoiceRequest, LegalAction, RejectedChoice, RequestType } from './types.js';

export interface SubmittedChoice {
  request: ChoiceRequest;
  requestType: RequestType;
  action: LegalAction;
  rqid: number;
  turn: number;
}

/**
 * Bookkeeping for one player's choices in a battle.
 *
 * A choice is accepted only once the simulator moves on without an error.
 * When the simulator rejects a choice, the offending action is dropped from
 * the retry so a stale request can never loop forever.
 */
export class ChoiceSession {
  readonly accepted: AcceptedChoice[] = [];
  readonly rejected: RejectedChoice[] = [];
  private pending: SubmittedChoice | null = null;
  private rqid = Number.NaN;
  private readonly rejectedIds = new Set<string>();

  /** Legal actions still eligible for this request (rejected ones removed). */
  begin(request: ChoiceRequest): LegalAction[] {
    const rqid = request.rqid ?? -1;
    if (rqid !== this.rqid) {
      this.rqid = rqid;
      this.rejectedIds.clear();
    }
    return enumerateActions(request).filter(action => !this.rejectedIds.has(action.id));
  }

  submit(choice: SubmittedChoice): void {
    this.pending = choice;
  }

  acceptPending(): void {
    if (!this.pending) return;
    this.accepted.push({
      rqid: this.pending.rqid,
      requestType: this.pending.requestType,
      turn: this.pending.turn,
      actionId: this.pending.action.id,
      choice: this.pending.action.choice,
    });
    this.pending = null;
  }

  /** Record a simulator error and return the request to retry, if any. */
  reject(error: string): SubmittedChoice | null {
    if (!this.pending) return null;
    const pending = this.pending;
    this.rejected.push({
      rqid: pending.rqid,
      turn: pending.turn,
      actionId: pending.action.id,
      choice: pending.action.choice,
      error,
    });
    this.rejectedIds.add(pending.action.id);
    this.pending = null;
    return pending;
  }
}
