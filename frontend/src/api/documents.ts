import { apiRequest } from './client'

import type {
  DocumentRecord,
  DocumentListResponse,
} from '../types/document'

export async function listDocuments(
  token: string,
  limit: number,
  offset: number,
  signal: AbortSignal,
): Promise<DocumentListResponse> {
  const parameters = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  })

  const response =
    await apiRequest<DocumentListResponse>(
      `/documents?${parameters.toString()}`,
      {
        method: 'GET',
        token,
        signal,
      },
    )

  if (
    !Array.isArray(response.items) ||
    response.limit !== limit ||
    response.offset !== offset ||
    typeof response.has_more !== 'boolean'
  ) {
    throw new Error('Invalid document list response.')
  }

  return response
}

export function uploadDocument(
  token: string,
  file: File,
): Promise<DocumentRecord> {
  const formData = new FormData()

  formData.append('file', file)

  return apiRequest<DocumentRecord>(
    '/documents/upload',
    {
      method: 'POST',
      token,
      body: formData,
    },
  )
}