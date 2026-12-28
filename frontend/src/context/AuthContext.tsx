import {
  createContext,
  useContext,
  useState,
} from 'react'

import type { ReactNode } from 'react'

import {
  getCurrentUser,
  loginUser,
} from '../api/auth'

import type {
  AuthUser,
  LoginRequest,
} from '../types/auth'

interface AuthSession {
  token: string
  user: AuthUser
}

interface AuthContextValue {
  user: AuthUser | null
  token: string | null
  isAuthenticated: boolean
  signIn: (credentials: LoginRequest) => Promise<void>
  signOut: () => void
}

const AuthContext = createContext<AuthContextValue | null>(
  null,
)

export function AuthProvider({
  children,
}: {
  children: ReactNode
}) {
  const [session, setSession] =
    useState<AuthSession | null>(null)

  async function signIn(credentials: LoginRequest) {
    const response = await loginUser(credentials)

    const user = await getCurrentUser(
      response.access_token,
    )

    setSession({
      token: response.access_token,
      user,
    })
  }

  function signOut() {
    setSession(null)
  }

  return (
    <AuthContext.Provider
      value={{
        user: session?.user ?? null,
        token: session?.token ?? null,
        isAuthenticated: session !== null,
        signIn,
        signOut,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth(): AuthContextValue {
  const context = useContext(AuthContext)

  if (!context) {
    throw new Error(
      'useAuth must be used within AuthProvider.',
    )
  }

  return context
}