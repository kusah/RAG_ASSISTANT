import {
  BrowserRouter,
  Navigate,
  Route,
  Routes,
} from 'react-router-dom'

import { AuthProvider } from './context/AuthContext'
import { ProtectedRoute } from './components/ProtectedRoute'

import { AuthPage } from './pages/AuthPage'
import { DashboardPage } from './pages/DashboardPage'
import { AskPage } from './pages/AskPage'
export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <Routes>
          <Route
            path="/login"
            element={
              <AuthPage key="login" mode="login" />
            }
          />

          <Route
            path="/register"
            element={
              <AuthPage key="register" mode="register" />
            }
          />

          <Route element={<ProtectedRoute />}>
            <Route
              path="/"
              element={<DashboardPage />}
            />

            <Route
              path="/ask"
              element={<AskPage />}
            />
          </Route>

          <Route
            path="*"
            element={<Navigate to="/" replace />}
          />
        </Routes>
      </AuthProvider>
    </BrowserRouter>
  )
}