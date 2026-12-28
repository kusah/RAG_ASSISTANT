import { useState } from 'react'

import type { FormEvent } from 'react'

import {
  Link,
  Navigate,
  useLocation,
  useNavigate,
} from 'react-router-dom'

import {
  ShieldCheck,
  FileText,
  Search,
} from 'lucide-react'

import { registerUser } from '../api/auth'
import { useAuth } from '../context/AuthContext'

interface AuthPageProps {
  mode: 'login' | 'register'
}

export function AuthPage({ mode }: AuthPageProps) {
  const navigate = useNavigate()
  const location = useLocation()

  const {
    isAuthenticated,
    signIn,
  } = useAuth()

  const registering = mode === 'register'

  const [username, setUsername] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const registrationComplete =
    location.state?.registered === true

  if (isAuthenticated) {
    return <Navigate to="/" replace />
  }

  async function handleSubmit(
    event: FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault()

    if (loading) return

    setError('')
    setLoading(true)

    try {
      if (registering) {
        await registerUser({
          username: username.trim(),
          email: email.trim(),
          password,
        })

        navigate('/login', {
          replace: true,
          state: { registered: true },
        })
      } else {
        await signIn({
          email: email.trim(),
          password,
        })

        navigate('/', { replace: true })
      }
    } catch (error) {
      setError(
        error instanceof Error
          ? error.message
          : 'Something went wrong.',
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="auth-layout">
      <section className="brand-panel">
        <div className="brand">
          <ShieldCheck size={32} />
          <span>VeritasRAG</span>
        </div>

        <div className="brand-content">
          <h1>
            Document intelligence,
            grounded in evidence.
          </h1>

          <p>
            Ask questions across your documents and inspect
            the evidence behind every answer.
          </p>

          <div className="feature-list">
            <div>
              <FileText size={22} />
              <span>Source citations and provenance</span>
            </div>

            <div>
              <Search size={22} />
              <span>Hybrid document retrieval</span>
            </div>

            <div>
              <ShieldCheck size={22} />
              <span>Claim verification and uncertainty</span>
            </div>
          </div>
        </div>
      </section>

      <section className="auth-panel">
        <div className="auth-form">
          <h2>
            {registering
              ? 'Create your account'
              : 'Welcome back'}
          </h2>

          <p className="muted">
            {registering
              ? 'Create an account to manage your documents.'
              : 'Sign in to your document workspace.'}
          </p>

          {!registering && registrationComplete && (
            <div className="success-message" role="status">
              Account created. You can now sign in.
            </div>
          )}

          {error && (
            <div className="error-message" role="alert">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit}>
            {registering && (
              <label>
                Username
                <input
                  value={username}
                  onChange={(event) =>
                    setUsername(event.target.value)
                  }
                  autoComplete="username"
                  placeholder="Your username"
                  required
                />
              </label>
            )}

            <label>
              Email address
              <input
                type="email"
                value={email}
                onChange={(event) =>
                  setEmail(event.target.value)
                }
                placeholder="you@example.com"
                autoComplete="email"
                required
              />
            </label>

            <label>
              Password
              <input
                type="password"
                value={password}
                onChange={(event) =>
                  setPassword(event.target.value)
                }
                autoComplete={
                  registering
                    ? 'new-password'
                    : 'current-password'
                }
                placeholder="Enter your password"
                required
              />
            </label>

            <button
              type="submit"
              className="primary-button"
              disabled={loading}
            >
              {loading
                ? 'Please wait...'
                : registering
                  ? 'Create account'
                  : 'Sign in'}
            </button>
          </form>

          <p className="auth-switch">
            {registering
              ? 'Already have an account?'
              : "Don't have an account?"}

            {' '}

            <Link
              to={registering ? '/login' : '/register'}
            >
              {registering ? 'Sign in' : 'Create account'}
            </Link>
          </p>
        </div>
      </section>
    </main>
  )
}