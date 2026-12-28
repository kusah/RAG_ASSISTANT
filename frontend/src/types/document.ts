export type ProcessingStatus =
  | 'pending'
  | 'processing'
  | 'completed'
  | 'failed'

export interface DocumentRecord {
  id: number
  filename: string
  sha256_hash: string
  file_size: number
  mime_type: string
  page_count: number
  chunk_count: number
  processing_status: ProcessingStatus
  uploaded_at: string
}

export interface DocumentListResponse {
  items: DocumentRecord[]
  limit: number
  offset: number
  has_more: boolean
}