import { useEffect, useState } from "react";
import { ApiError, fetchDemoAvailable, startDemo } from "../api";

interface Props {
  /** The ?auth_error=... code the server redirected back with, if any. */
  error: string;
  /** Called once a demo guest session has started. */
  onDemoStarted: () => void;
}

export function authErrorMessage(code: string): string {
  if (!code) return "";
  if (code === "access_denied")
    return "Google didn't allow that sign-in. This app is invite-only: ask the owner to add your Google account as a test user.";
  if (code === "expired") return "That sign-in link expired or was opened in another tab. Please try again.";
  return "Sign-in failed. Please try again.";
}

export default function SignIn({ error, onDemoStarted }: Props) {
  const [demoAvailable, setDemoAvailable] = useState(false);
  const [demoBusy, setDemoBusy] = useState(false);
  const [demoError, setDemoError] = useState("");
  const message = demoError || authErrorMessage(error);

  useEffect(() => {
    fetchDemoAvailable().then(setDemoAvailable);
  }, []);

  const tryDemo = async () => {
    setDemoBusy(true);
    setDemoError("");
    try {
      await startDemo();
      onDemoStarted();
    } catch (err) {
      setDemoError(err instanceof ApiError ? err.message : "Couldn't start the demo. Please try again.");
      setDemoBusy(false);
    }
  };
  return (
    <div className="signin">
      <section className="signin-card">
        <div className="brand">
          <svg viewBox="0 0 32 32" width="26" height="26" aria-hidden="true">
            <rect x="4" y="14" width="6" height="14" rx="1.5" />
            <rect x="13" y="8" width="6" height="20" rx="1.5" />
            <rect x="22" y="3" width="6" height="25" rx="1.5" />
          </svg>
          <h1>Document Assistant</h1>
        </div>
        <p>
          Upload PDFs, Word documents and spreadsheets and get cited answers from them. Your documents are private
          to your account.
        </p>
        {message && (
          <p className="msg-error" role="alert">
            {message}
          </p>
        )}
        <a className="btn btn-google" href="/api/auth/login">
          <svg viewBox="0 0 48 48" width="18" height="18" aria-hidden="true">
            <path fill="#EA4335" d="M24 9.5c3.5 0 6.6 1.2 9.1 3.6l6.8-6.8C35.8 2.4 30.3 0 24 0 14.6 0 6.6 5.4 2.6 13.3l7.9 6.1C12.4 13.7 17.7 9.5 24 9.5z" />
            <path fill="#4285F4" d="M46.1 24.6c0-1.6-.1-3.1-.4-4.6H24v9h12.4c-.5 2.9-2.2 5.3-4.6 7l7.4 5.7c4.3-4 6.9-9.9 6.9-17.1z" />
            <path fill="#FBBC05" d="M10.5 28.6c-.5-1.4-.8-3-.8-4.6s.3-3.2.8-4.6l-7.9-6.1C1 16.6 0 20.2 0 24s1 7.4 2.6 10.7l7.9-6.1z" />
            <path fill="#34A853" d="M24 48c6.5 0 11.9-2.1 15.9-5.8l-7.4-5.7c-2.1 1.4-4.8 2.3-8.5 2.3-6.3 0-11.6-4.2-13.5-10l-7.9 6.1C6.6 42.6 14.6 48 24 48z" />
          </svg>
          Sign in with Google
        </a>
        {demoAvailable && (
          <>
            <div className="signin-or" aria-hidden="true">
              <span>or</span>
            </div>
            <button type="button" className="btn btn-ghost btn-demo" onClick={tryDemo} disabled={demoBusy}>
              {demoBusy ? "Starting the demo…" : "Try the demo, no sign-in needed"}
            </button>
          </>
        )}
        <p className="signin-note">
          {demoAvailable
            ? "Uploading your own documents is limited to invited accounts. The demo uses a shared sample library."
            : "Access is limited to invited accounts."}
        </p>
      </section>
    </div>
  );
}
