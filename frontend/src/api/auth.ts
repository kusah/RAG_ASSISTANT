import { apiRequest } from './client'

import type {
  AuthUser,
  LoginRequest,
  RegisterRequest,
  TokenResponse,
} from '../types/auth'

export async function loginUser(
  credentials: LoginRequest,
): Promise<TokenResponse> {
  const response = await apiRequest<TokenResponse>(
    '/auth/login',
    {
      method: 'POST',

      headers: {
        'Content-Type': 'application/json',
      },

      body: JSON.stringify(credentials),
    },
  )

  if (
    typeof response.access_token !== 'string' ||
    !response.access_token.trim() ||
    typeof response.token_type !== 'string' ||
    response.token_type.toLowerCase() !== 'bearer'
  ) {
    throw new Error('Invalid authentication response.')
  }

  return response
}

export function registerUser(
  credentials: RegisterRequest,
): Promise<AuthUser> {
  return apiRequest<AuthUser>('/auth/register', {
    method: 'POST',

    headers: {
      'Content-Type': 'application/json',
    },

    body: JSON.stringify(credentials),
  })
}

export async function getCurrentUser(
  token: string,
): Promise<AuthUser> {
  const user = await apiRequest<AuthUser>('/auth/me', {
    method: 'GET',
    token,
  })

  if (
    !Number.isInteger(user.id) ||
    user.id <= 0 ||
    typeof user.username !== 'string' ||
    typeof user.email !== 'string'
  ) {
    throw new Error('Invalid user response.')
  }

  return user
}