import { useEffect, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import type { Session } from "@supabase/supabase-js";
import { ArrowRight, ShieldCheck } from "lucide-react";

import { supabaseClient, supabaseConfigReady } from "./supabase";

type AuthGateProps = {
  children: (session: Session) => ReactNode;
};

type AuthMode = "signin" | "signup";

// Public student deployments can use Google OAuth so they do not depend on
// Supabase's restricted built-in email sender. Local development keeps the
// existing email/password flow unless this variable is explicitly enabled.
const GOOGLE_ONLY = import.meta.env.VITE_AUTH_GOOGLE_ONLY === "true";

export function AuthGate({ children }: AuthGateProps) {
  const [session, setSession] = useState<Session | null>(null);
  const [loading, setLoading] = useState(true);
  const [mode, setMode] = useState<AuthMode>("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [recoveryMode, setRecoveryMode] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    if (!supabaseClient) {
      setLoading(false);
      return;
    }

    let active = true;
    const { data: { subscription } } = supabaseClient.auth.onAuthStateChange((event, nextSession) => {
      if (!active) return;
      setSession(nextSession);
      if (event === "PASSWORD_RECOVERY") setRecoveryMode(true);
      if (event === "SIGNED_OUT") {
        setRecoveryMode(false);
        setPassword("");
        setNewPassword("");
      }
    });

    void supabaseClient.auth.getSession()
      .then(({ data, error: sessionError }) => {
        if (!active) return;
        if (sessionError) setError(sessionError.message);
        setSession(data.session);
      })
      .catch((sessionError: unknown) => {
        if (active) setError(sessionError instanceof Error ? sessionError.message : "Could not restore your session.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
      subscription.unsubscribe();
    };
  }, []);

  const submitAuth = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!supabaseClient) return;
    setBusy(true);
    setError("");
    setMessage("");
    try {
      if (mode === "signup") {
        const { data, error: signUpError } = await supabaseClient.auth.signUp({
          email: email.trim(),
          password,
          options: { emailRedirectTo: window.location.origin },
        });
        if (signUpError) throw signUpError;
        if (!data.session) {
          setMessage("Account created. Check your email to confirm your address, then sign in.");
        } else {
          setMessage("Your account has been created.");
        }
      } else {
        const { error: signInError } = await supabaseClient.auth.signInWithPassword({
          email: email.trim(),
          password,
        });
        if (signInError) throw signInError;
      }
    } catch (authError) {
      setError(authError instanceof Error ? authError.message : "Authentication failed.");
    } finally {
      setBusy(false);
    }
  };

  const startGoogleSignIn = async () => {
    if (!supabaseClient) return;
    setBusy(true);
    setError("");
    setMessage("");
    try {
      const { error: oauthError } = await supabaseClient.auth.signInWithOAuth({
        provider: "google",
        options: { redirectTo: window.location.origin },
      });
      if (oauthError) throw oauthError;
    } catch (oauthError) {
      setError(oauthError instanceof Error ? oauthError.message : "Google sign-in could not be started.");
      setBusy(false);
    }
  };

  const requestPasswordReset = async () => {
    if (!supabaseClient) return;
    if (!email.trim()) {
      setError("Enter your email address first.");
      return;
    }
    setBusy(true);
    setError("");
    setMessage("");
    try {
      const { error: resetError } = await supabaseClient.auth.resetPasswordForEmail(email.trim(), {
        redirectTo: window.location.origin,
      });
      if (resetError) throw resetError;
      setMessage("Password reset instructions have been sent if that account exists.");
    } catch (resetError) {
      setError(resetError instanceof Error ? resetError.message : "Could not request a password reset.");
    } finally {
      setBusy(false);
    }
  };

  const updatePassword = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!supabaseClient) return;
    if (newPassword.length < 8) {
      setError("Use a password with at least 8 characters.");
      return;
    }
    setBusy(true);
    setError("");
    setMessage("");
    try {
      const { error: updateError } = await supabaseClient.auth.updateUser({ password: newPassword });
      if (updateError) throw updateError;
      setRecoveryMode(false);
      setNewPassword("");
      setMessage("Password updated. You can now continue to AegisRAG.");
    } catch (updateError) {
      setError(updateError instanceof Error ? updateError.message : "Could not update your password.");
    } finally {
      setBusy(false);
    }
  };

  if (loading) {
    return (
      <main className="auth-screen">
        <section className="auth-card" aria-live="polite">
          <div className="auth-brand"><span className="brand-mark"><ShieldCheck size={23} /></span><strong>AegisRAG</strong></div>
          <p className="auth-subtitle">Restoring your secure session…</p>
        </section>
      </main>
    );
  }

  if (session && !recoveryMode) return <>{children(session)}</>;

  return (
    <main className="auth-screen">
      <section className="auth-card">
        <div className="auth-brand">
          <span className="brand-mark"><ShieldCheck size={23} /></span>
          <div className="brand-copy"><strong>Aegis<span>RAG</span></strong><small>PERSONAL KNOWLEDGE WORKSPACE</small></div>
        </div>

        <span className="section-kicker">
          {recoveryMode ? "ACCOUNT RECOVERY" : GOOGLE_ONLY ? "STUDENT ACCESS" : "SECURE SIGN IN"}
        </span>
        <h1 className="auth-title">
          {recoveryMode
            ? "Choose a new password"
            : GOOGLE_ONLY
              ? "Welcome to AegisRAG."
              : mode === "signin"
                ? "Welcome back."
                : "Create your account."}
        </h1>
        <p className="auth-subtitle">
          {recoveryMode
            ? "Choose a new password for your AegisRAG account."
            : GOOGLE_ONLY
              ? "Continue with your university or personal Google account. Your documents and conversations stay attached to your own account."
              : mode === "signin"
                ? "Sign in to your private document workspace. Your files and conversations belong to your account."
                : "Create a personal account to start building your private document library."}
        </p>

        {!supabaseConfigReady ? (
          <div className="auth-config-error">
            Supabase is not configured. Set VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY in the frontend environment.
          </div>
        ) : recoveryMode ? (
          <form className="auth-form" onSubmit={updatePassword}>
            <label className="field">
              <span>New password</span>
              <input type="password" value={newPassword} onChange={(event) => setNewPassword(event.target.value)} minLength={8} autoComplete="new-password" required />
            </label>
            <button className="button button-primary" type="submit" disabled={busy}>
              {busy ? "Updating password…" : "Update password"} <ArrowRight size={15} />
            </button>
          </form>
        ) : GOOGLE_ONLY ? (
          <div className="auth-form">
            <button className="button button-primary" type="button" onClick={() => void startGoogleSignIn()} disabled={busy}>
              <span aria-hidden="true" style={{ fontWeight: 800, fontSize: 16 }}>G</span>
              {busy ? "Connecting to Google…" : "Continue with Google"}
              <ArrowRight size={15} />
            </button>
          </div>
        ) : (
          <form className="auth-form" onSubmit={submitAuth}>
            <label className="field">
              <span>Email address</span>
              <input type="email" value={email} onChange={(event) => setEmail(event.target.value)} autoComplete="email" required />
            </label>
            <label className="field">
              <span>Password</span>
              <input type="password" value={password} onChange={(event) => setPassword(event.target.value)} minLength={8} autoComplete={mode === "signin" ? "current-password" : "new-password"} required />
            </label>
            <button className="button button-primary" type="submit" disabled={busy}>
              {busy ? "Please wait…" : mode === "signin" ? "Sign in" : "Create account"} <ArrowRight size={15} />
            </button>
          </form>
        )}

        {message && <p className="auth-message" role="status">{message}</p>}
        {error && <p className="auth-error" role="alert">{error}</p>}

        {!recoveryMode && supabaseConfigReady && !GOOGLE_ONLY && (
          <div className="auth-links">
            <button className="auth-link-button" type="button" onClick={() => { setMode(mode === "signin" ? "signup" : "signin"); setError(""); setMessage(""); }}>
              {mode === "signin" ? "Create an account" : "Already have an account? Sign in"}
            </button>
            {mode === "signin" && <button className="auth-link-button" type="button" onClick={() => void requestPasswordReset()} disabled={busy}>Forgot password?</button>}
          </div>
        )}
        {recoveryMode && <div className="auth-links"><button className="auth-link-button" type="button" onClick={() => { setRecoveryMode(false); setError(""); setMessage(""); }}>Back to sign in</button></div>}

        <p className="auth-footnote">
          AegisRAG uses Supabase to manage identity. The API receives a signed user session; no shared API token is stored in your browser.
        </p>
      </section>
    </main>
  );
}
