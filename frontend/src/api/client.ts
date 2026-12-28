type ApiOptions = RequestInit & {
  token?: string
}

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)

    this.name = 'ApiError'
    this.status = status
  }
}

export async function apiRequest<T>(
  path: `/${string}`,
  options: ApiOptions = {},
): Promise<T> {
  if (path.startsWith('//')) {
    throw new Error('Invalid API path.')
  }

  const { token, ...requestOptions } = options

  const headers = new Headers(requestOptions.headers)

  headers.set('Accept', 'application/json')

  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }

  let response: Response

  try {
    response = await fetch(`/api${path}`, {
      ...requestOptions,
      headers,
      redirect: 'error',
    })
  } catch {
    throw new ApiError(
      0,
      'Unable to connect to the server.',
    )
  }

  const data: unknown = await response
    .json()
    .catch(() => null)

  if (!response.ok) {
    let message = 'Request failed. Please try again.'

    if (
      data !== null &&
      typeof data === 'object' &&
      'detail' in data &&
      typeof data.detail === 'string'
    ) {
      message = data.detail
    }

    if (response.status === 422) {
      message = 'Please check the supplied information.'
    }

    throw new ApiError(response.status, message)
  }

  if (data === null) {
    throw new ApiError(
      response.status,
      'Invalid server response.',
    )
  }

  return data as T
}