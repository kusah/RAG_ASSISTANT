import { useState } from 'react'

import type {
  VerifiedQAResponse,
  AnswerStatus,
} from '../types/qa'

const STATUS_LABELS: Record<AnswerStatus, string> = {
  verified: 'Claims supported by NLI',
  partially_verified: 'Partially verified',
  insufficient_evidence: 'Insufficient evidence',
  conflicting_evidence: 'Conflicting evidence',
}

export function QAResult({
  result,
}: {
  result: VerifiedQAResponse
}) {
  const [selectedId, setSelectedId] = useState(
    result.evidence[0]?.evidence_id ?? '',
  )

  const answer = result.answer
  const analysis = result.conflict_analysis

  const selectedEvidence = result.evidence.find(
    (item) => item.evidence_id === selectedId,
  )

  const hasConflict =
    answer.source_conflict ||
    answer.conflicting_claims.length > 0 ||
    analysis.verified_conflict_count > 0

  const relevantFindings = analysis.findings.filter(
    (finding) =>
      finding.decision !== 'no_conflict_detected',
  )

  function citation(evidenceId: string) {
    return (
      <button
        type="button"
        className="citation-button"
        onClick={() => setSelectedId(evidenceId)}
      >
        {evidenceId}
        {result.evidence.find(
          (item) => item.evidence_id === evidenceId,
        ) && (
          <>
            {' · Page '}
            {
              result.evidence.find(
                (item) => item.evidence_id === evidenceId,
              )?.page_number
            }
          </>
        )}
      </button>
    )
  }

  return (
    <div className="qa-results">

      <section className="workspace-card answer-panel">

        <div className="result-heading">
          <h2>Answer</h2>

          <span
            className={`answer-status answer-${answer.status}`}
          >
            {STATUS_LABELS[answer.status]}
          </span>
        </div>

        <p className="result-question">
          {result.question}
        </p>

        <p className="muted">
          Mode: {result.answer_mode}
        </p>

        {hasConflict && (
          <div className="qa-notice notice-danger" role="alert">
            <strong>Conflicting information detected</strong>
            <p>
              Do not treat the individually supported claims
              as a consistent conclusion across documents.
            </p>
          </div>
        )}

        {analysis.uncertain_count > 0 && (
          <div className="qa-notice notice-warning">
            <strong>Uncertain source comparisons</strong>
            <p>
              {analysis.uncertain_count} comparisons could
              not receive a conclusive conflict decision.
            </p>
          </div>
        )}

        {answer.supported_claims.length > 0 && (
          <div className="claim-list">

            <h3>NLI-supported claims</h3>

            {answer.supported_claims.map(
              (claim, index) => (
                <article
                  key={index}
                  className="claim-card supported-card"
                >
                  <p>{claim.claim}</p>

                  <div className="citation-list">
                    {claim.evidence_results.map(
                      (evidence) => (
                        <div
                          className="citation-result"
                          key={evidence.evidence_id}
                        >
                          {citation(evidence.evidence_id)}

                          <small>
                            Entailment:{' '}
                            {(
                              evidence.prediction.entailment * 100
                            ).toFixed(1)}%
                          </small>
                        </div>
                      ),
                    )}
                  </div>
                </article>
              ),
            )}

          </div>
        )}

        {answer.supported_claims.length === 0 && (
          <div className="qa-notice notice-neutral">
            No semantically verified answer could be
            established from the retrieved evidence.
          </div>
        )}

        {result.source_matched_excerpts.length > 0 && (
          <div className="claim-list">

            <h3>Unverified source excerpts</h3>

            <p className="muted">
              These statements occur in the cited source,
              but semantic verification was inconclusive.
              Inspect the complete context before using them.
            </p>

            {result.source_matched_excerpts.map(
              (excerpt, index) => (
                <article
                  key={index}
                  className="claim-card uncertain-card"
                >
                  <span className="answer-status answer-partially_verified">
                    Source matched · Unverified
                  </span>

                  <p className="source-text">
                    {excerpt.text}
                  </p>

                  {citation(excerpt.evidence_id)}

                </article>
              ),
            )}

          </div>
        )}

        {answer.conflicting_claims.length > 0 && (
          <div className="claim-list">

            <h3>Conflicting claim verification</h3>

            {answer.conflicting_claims.map(
              (claim, index) => (
                <article
                  key={index}
                  className="claim-card conflicting-card"
                >
                  <p>{claim.claim}</p>

                  {claim.evidence_results.map(
                    (evidence) => (
                      <div
                        key={evidence.evidence_id}
                        className="citation-result"
                      >
                        {citation(evidence.evidence_id)}

                        <small>
                          Contradiction:{' '}
                          {(
                            evidence.prediction.contradiction * 100
                          ).toFixed(1)}%
                        </small>
                      </div>
                    ),
                  )}
                </article>
              ),
            )}

          </div>
        )}

        {answer.rejected_claims.length > 0 && (
          <p className="muted">
            {answer.rejected_claims.length} claims were
            rejected by semantic verification.
          </p>
        )}

        <section className="conflict-section">

          <h3>Cross-document conflict analysis</h3>

          {analysis.status === 'not_run' && (
            <p className="muted">
              Conflict analysis was not requested.
            </p>
          )}

          {analysis.status === 'not_applicable' && (
            <p className="muted">
              Cross-document analysis was not applicable
              to the retrieved evidence.
            </p>
          )}

          {analysis.status === 'completed' &&
            relevantFindings.length === 0 && (
              <p className="muted">
                No conflicts detected among evaluated pairs.
                This does not establish complete consistency.
              </p>
            )}

          {(analysis.status === 'partial' ||
            analysis.status === 'failed') && (
            <div className="qa-notice notice-warning">
              Conflict analysis was incomplete.
              Additional conflicts may remain undetected.
            </div>
          )}

          {relevantFindings.map((finding, index) => (
            <details
              key={index}
              className="conflict-finding"
            >
              <summary>
                {finding.decision === 'conflict'
                  ? 'Detected source conflict'
                  : 'Uncertain source comparison'}
              </summary>

              <p className="muted">
                {finding.reason}
              </p>

              <article className="claim-card">
                <p className="source-text">
                  {finding.pair.left.text}
                </p>

                {citation(finding.pair.left.evidence_id)}
              </article>

              <article className="claim-card">
                <p className="source-text">
                  {finding.pair.right.text}
                </p>

                {citation(finding.pair.right.evidence_id)}
              </article>

            </details>
          ))}

        </section>

      </section>

      <aside className="workspace-card evidence-panel">

        <h2>Source evidence</h2>

        {result.evidence.length === 0 && (
          <p className="muted">
            No evidence was retrieved.
          </p>
        )}

        <div className="evidence-selector">

          {result.evidence.map((item) => (
            <button
              key={item.evidence_id}
              type="button"
              aria-pressed={
                selectedId === item.evidence_id
              }
              className={
                selectedId === item.evidence_id
                  ? 'evidence-option selected'
                  : 'evidence-option'
              }
              onClick={() =>
                setSelectedId(item.evidence_id)
              }
            >
              <strong>{item.evidence_id}</strong>

              <span>{item.document_name}</span>

              <small>Page {item.page_number}</small>
            </button>
          ))}

        </div>

        {selectedEvidence && (
          <div className="evidence-preview">

            <h3>
              {selectedEvidence.document_name}
            </h3>

            <p className="muted">
              Page {selectedEvidence.page_number}
              {' · Chunk '}
              {selectedEvidence.chunk_index}
            </p>

            <div className="source-text">
              {selectedEvidence.text}
            </div>

          </div>
        )}

        <div className="qa-metrics">

          <h3>Pipeline performance</h3>

          <dl>
            <div>
              <dt>Retrieved candidates</dt>
              <dd>
                {result.retrieval.retrieved_candidates}
              </dd>
            </div>

            <div>
              <dt>Selected evidence</dt>
              <dd>{result.retrieval.selected_evidence}</dd>
            </div>

            <div>
              <dt>Supported claims</dt>
              <dd>{result.supported_count}</dd>
            </div>

            <div>
              <dt>Total latency</dt>
              <dd>
                {(
                  result.timings.total_ms / 1000
                ).toFixed(2)} s
              </dd>
            </div>
          </dl>

        </div>

      </aside>

    </div>
  )
}