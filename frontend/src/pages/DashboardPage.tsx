import {
  useEffect,
  useRef,
  useState,
} from 'react'

import type { FormEvent } from 'react'

import {
  ShieldCheck,
  LogOut,
  FileText,
  Upload,
  RefreshCw,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react'
import { Link } from 'react-router-dom'
import { useAuth } from '../context/AuthContext'

import { ApiError } from '../api/client'

import {
  listDocuments,
  uploadDocument,
} from '../api/documents'

import type {
  DocumentListResponse,
} from '../types/document'


const PAGE_SIZE = 10


function formatBytes(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`
  }

  return `${(
    bytes / (1024 * 1024)
  ).toFixed(2)} MB`
}


export function DashboardPage() {
  const { user, token, signOut } = useAuth()

  const [page, setPage] =
    useState<DocumentListResponse | null>(null)

  const [offset, setOffset] = useState(0)
  const [revision, setRevision] = useState(0)

  const [loading, setLoading] = useState(true)
  const [listError, setListError] = useState('')

  const [file, setFile] = useState<File | null>(null)

  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState('')
  const [uploadSuccess, setUploadSuccess] = useState('')

  const fileInput = useRef<HTMLInputElement>(null)


  useEffect(() => {
    if (!token) return

    const controller = new AbortController()

    async function loadDocuments() {
      if (!token) return

      setLoading(true)
      setListError('')
      setPage(null)

      try {
        const response = await listDocuments(
          token,
          PAGE_SIZE,
          offset,
          controller.signal,
        )

        if (!controller.signal.aborted) {
          setPage(response)
        }
      } catch (error) {
        if (controller.signal.aborted) return

        if (
          error instanceof ApiError &&
          error.status === 401
        ) {
          signOut()
          return
        }

        setListError(
          error instanceof Error
            ? error.message
            : 'Unable to load documents.',
        )
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false)
        }
      }
    }

    void loadDocuments()

    return () => controller.abort()

  }, [token, offset, revision, signOut])


  async function handleUpload(
    event: FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault()

    if (!token || !file || uploading) return

    setUploadError('')
    setUploadSuccess('')

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setUploadError('Please choose a PDF document.')
      return
    }

    if (file.size <= 0) {
      setUploadError('The selected PDF is empty.')
      return
    }

    setUploading(true)

    try {
      const document = await uploadDocument(
        token,
        file,
      )

      setUploadSuccess(
        `${document.filename} uploaded successfully.`,
      )

      setFile(null)

      if (fileInput.current) {
        fileInput.current.value = ''
      }

      setOffset(0)
      setRevision((value) => value + 1)

    } catch (error) {
      if (
        error instanceof ApiError &&
        error.status === 401
      ) {
        signOut()
        return
      }

      setUploadError(
        error instanceof Error
          ? error.message
          : 'Document upload failed.',
      )
    } finally {
      setUploading(false)
    }
  }


  return (
    <div className="workspace">

      <header className="workspace-header">
        <div className="brand">
          <ShieldCheck size={28} />
          <span>VeritasRAG</span>
        </div>

        <button
          className="logout-button"
          onClick={signOut}
        >
          <LogOut size={18} />
          Sign out
        </button>
      </header>

      <main className="workspace-content">

        <p className="muted">{user?.email}</p>

        <h1>Welcome, {user?.username}</h1>
        <div className="workspace-navigation">
            <Link className="primary-button" to="/ask">
                Ask all my documents
            </Link>
        </div>

        <div className="document-workspace">

          <section className="workspace-card upload-card">

            <div className="section-heading">
              <Upload size={24} />
              <h2>Upload document</h2>
            </div>

            <p className="muted">
              Add a PDF to your private document library.
            </p>

            <form onSubmit={handleUpload}>

              <label className="file-label">
                Select a PDF file

                <input
                  ref={fileInput}
                  type="file"
                  accept=".pdf,application/pdf"
                  disabled={uploading}
                  onChange={(event) => {
                    setFile(
                      event.target.files?.[0] ?? null,
                    )

                    setUploadError('')
                    setUploadSuccess('')
                  }}
                />
              </label>

              {file && (
                <p className="selected-file">
                  {file.name} · {formatBytes(file.size)}
                </p>
              )}

              <button
                className="primary-button upload-button"
                type="submit"
                disabled={!file || uploading}
              >
                <Upload size={18} />

                {uploading
                  ? 'Uploading and processing...'
                  : 'Upload PDF'}
              </button>

            </form>

            {uploadError && (
              <div
                className="error-message"
                role="alert"
              >
                {uploadError}
              </div>
            )}

            {uploadSuccess && (
              <div
                className="success-message"
                role="status"
              >
                {uploadSuccess}
              </div>
            )}

          </section>

          <section className="workspace-card library-card">

            <div className="library-heading">

              <div className="section-heading">
                <FileText size={24} />
                <h2>My documents</h2>
              </div>

              <button
                className="secondary-button"
                disabled={loading}
                onClick={() =>
                  setRevision((value) => value + 1)
                }
              >
                <RefreshCw size={16} />
                Refresh
              </button>

            </div>

            {loading && (
              <p className="muted" role="status">
                Loading documents...
              </p>
            )}

            {listError && (
              <div
                className="error-message"
                role="alert"
              >
                {listError}
              </div>
            )}

            {!loading &&
              !listError &&
              page?.items.length === 0 && (
                <div className="empty-library">
                  <FileText size={40} />

                  <h3>No documents on this page</h3>

                  <p className="muted">
                    {offset === 0
                      ? 'Upload your first PDF to get started.'
                      : 'Return to the previous page.'}
                  </p>
                </div>
              )}

            {page && page.items.length > 0 && (

              <div className="document-list">

                {page.items.map((document) => (
                  <article
                    className="document-row"
                    key={document.id}
                  >

                    <div className="document-file-icon">
                      <FileText size={24} />
                    </div>

                    <div className="document-info">
                      <h3>{document.filename}</h3>

                      <p>
                        {formatBytes(document.file_size)}
                        {' · '}
                        {document.page_count} pages
                        {' · '}
                        {document.chunk_count} chunks
                      </p>

                      <p>
                        Uploaded{' '}
                        {document.uploaded_at.slice(0, 10)}
                      </p>
                    </div>

                    <span
                      className={
                        `document-status status-${document.processing_status}`
                      }
                    >
                      {document.processing_status}
                    </span>
                    {document.processing_status === 'completed' &&
                        document.chunk_count > 0 && (
                            <Link
                                className="secondary-button"
                                to={`/ask?document_id=${document.id}`}
                                state={{
                                documentName: document.filename,
                            }}
                        >
                            Ask AI
                        </Link>
                    )}

                  </article>
                ))}

              </div>

            )}

            <div className="pagination">

              <button
                className="secondary-button"
                disabled={loading || offset === 0}
                onClick={() =>
                  setOffset(
                    Math.max(0, offset - PAGE_SIZE),
                  )
                }
              >
                <ChevronLeft size={16} />
                Previous
              </button>

              <span className="muted">
                Page {Math.floor(offset / PAGE_SIZE) + 1}
              </span>

              <button
                className="secondary-button"
                disabled={loading || !page?.has_more}
                onClick={() =>
                  setOffset(offset + PAGE_SIZE)
                }
              >
                Next
                <ChevronRight size={16} />
              </button>

            </div>

          </section>

        </div>

      </main>
    </div>
  )
}