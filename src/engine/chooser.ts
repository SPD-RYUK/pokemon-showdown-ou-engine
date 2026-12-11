import { enumerateActions } from './actions.js';
import type { AcceptedChoice, ChoiceRequest, LegalAction, RejectedChoice, RequestType } from './types.js';

export interface SubmittedChoice {
  request: ChoiceRequest;
  requestType: RequestType;
  action: LegalAction;
  rqid: number;
  turn: number;
}

interface Decision {
  request: ChoiceRequest;
  rqid: number | null;
  rejectedIds: Set<string>;
  submitted: SubmittedChoice | null;
  /** True after an [Unavailable choice] error: a corrected request is coming. */
  awaitingCorrection: boolean;
}

/**
 * Bookkeeping for one player's choices in a battle.
 *
 * Lifecycle per decision: `begin` opens a decision, `submit` records the one
 * choice sent for it, the next request (or end of battle) `acceptPending`
 * closes it into the accepted transcript. A simulator error `reject`s the
 * submitted choice: it is recorded as rejected, excluded only from the retry
 * of that same decision (`begin(..., { retry: true })`), and can be offered
 * again by later decisions. Requests without an rqid follow the same
 * lifecycle; scoping never depends on the request id.
 */
export class ChoiceSession {
  readonly accepted: AcceptedChoice[] = [];
  readonly rejected: RejectedChoice[] = [];
  private decision: Decision | null = null;

  /**
   * Open a decision (default) or list the actions still legal on a retry of
   * the current decision. Opening a decision discards any previous
   * decision's rejections.
   */
  begin(request: ChoiceRequest, options: { retry?: boolean } = {}): LegalAction[] {
    const legal = enumerateActions(request);
    if (request.wait) return legal;

    if (options.retry) {
      if (!this.decision) throw new Error('begin(retry) requires an open decision');
      this.decision.awaitingCorrection = false;
      return legal.filter(action => !this.decision!.rejectedIds.has(action.id));
    }

    this.decision = {
      request,
      rqid: request.rqid ?? null,
      rejectedIds: new Set(),
      submitted: null,
      awaitingCorrection: false,
    };
    return legal;
  }

  /** Whether an [Unavailable choice] error is waiting for its corrected request. */
  isAwaitingCorrection(): boolean {
    return !!this.decision?.awaitingCorrection && !this.decision.submitted;
  }

  /** Actions still legal for the open decision, excluding its rejected ones. */
  legalActions(): LegalAction[] {
    if (!this.decision) throw new Error('legalActions() requires an open decision');
    return enumerateActions(this.decision.request).filter(
      action => !this.decision!.rejectedIds.has(action.id),
    );
  }

  /** Record the single choice submitted for the open decision. */
  submit(choice: SubmittedChoice): void {
    if (!this.decision) throw new Error('submit() requires an open decision (call begin first)');
    if (this.decision.submitted) {
      throw new Error(
        `Decision already has a submitted choice (${this.decision.submitted.action.id}); ` +
          'a correction must reject or accept it before submitting again',
      );
    }
    const legal = this.legalActions();
    if (!legal.some(action => action.id === choice.action.id)) {
      throw new Error(`Submitted action ${choice.action.id} is not legal for the open decision`);
    }
    this.decision.submitted = choice;
  }

  /** Close the open decision, recording its submitted choice as accepted. */
  acceptPending(): void {
    if (!this.decision?.submitted) return;
    const submitted = this.decision.submitted;
    this.accepted.push({
      rqid: submitted.rqid,
      requestType: submitted.requestType,
      turn: submitted.turn,
      actionId: submitted.action.id,
      choice: submitted.action.choice,
    });
    this.decision = null;
  }

  /**
   * Record a simulator error against the submitted choice and return it so
   * the caller can retry the same decision without that action. The rejected
   * choice never enters the accepted transcript.
   *
   * With `awaitingCorrection`, no retry is submitted yet: the simulator sends
   * an updated request (e.g. `trapped: true`) that must be answered once.
   */
  reject(error: string, options: { awaitingCorrection?: boolean } = {}): SubmittedChoice | null {
    if (!this.decision?.submitted) return null;
    const submitted = this.decision.submitted;
    this.rejected.push({
      rqid: submitted.rqid,
      turn: submitted.turn,
      actionId: submitted.action.id,
      choice: submitted.action.choice,
      error,
    });
    this.decision.rejectedIds.add(submitted.action.id);
    this.decision.submitted = null;
    this.decision.awaitingCorrection = options.awaitingCorrection ?? false;
    return submitted;
  }
}
