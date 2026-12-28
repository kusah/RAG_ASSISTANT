import { apiRequest } from './client'

import type {
  QARequest,
  VerifiedQAResponse,
} from '../types/qa'

export async function askQuestion(
  token: string,
  request: QARequest,
  signal: AbortSignal,
): Promise<VerifiedQAResponse> {
  const result = await apiRequest<VerifiedQAResponse>(
    '/qa/ask',
    {
      method: 'POST',

      token,
      signal,

      headers: {
        'Content-Type': 'application/json',
      },

      body: JSON.stringify(request),
    },
  )

  if (
    typeof result.question !== 'string' ||
    !result.answer ||
    !result.conflict_analysis ||
    !result.retrieval ||
    !result.timings ||
    !Array.isArray(result.evidence) ||
    !Array.isArray(result.source_matched_excerpts) ||
    !Array.isArray(result.answer.supported_claims) ||
    !Array.isArray(result.answer.rejected_claims) ||
    !Array.isArray(result.answer.conflicting_claims) ||
    !Array.isArray(result.conflict_analysis.findings)
  ) {
    throw new Error('Invalid QA response.')
  }

  return result
}