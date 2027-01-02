/** NyayaSetu API Client: Public Sign Up / Log In, Dual-Engine Case Finder (NyayaSetu AI vs Gemini), and Case Downloads. */

export interface UserPublic {
  id: string;
  email: string;
  full_name: string;
  role: string;
}

export interface TokenPair {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
  user: UserPublic;
}

export interface StatuteMatch {
  section: string;
  act_name: string;
  title: string;
  summary: string;
  era: string;
}

export interface CitationLink {
  case_id: string;
  case_title: string;
  judgment_year: number | null;
  file_number: string | null;
  match_type: string;
}

export interface ChronologyStep {
  step_id: string;
  year_label: string;
  stage: string;
  short_label: string;
  detail: string;
  parent_id?: string | null;
  court_tag?: string | null;
}

export interface CourtCaseDossier {
  case_id: string;
  case_title: string;
  cites_count?: number;
  cited_by_count?: number;
  pagerank_score?: number;
  cites_cases?: CitationLink[];
  cited_by_cases?: CitationLink[];
  file_number: string | null;
  court: string;
  court_level?: string;
  state?: string;
  binding_scope?: string;
  judgment_year: number | null;
  years_elapsed: number | null;
  timeline: string | null;
  judge: string | null;
  petitioner: string | null;
  respondent: string | null;
  petitioner_counsel: string | null;
  respondent_counsel: string | null;
  forwardings: string | null;
  state_submission?: string | null;
  matter_id?: string | null;
  neutral_citation?: string | null;
  verbatim_order?: string | null;
  verbatim_order_page?: string | null;
  authorities_cited?: string[];
  sections_cited: string[];
  holdings: string;
  chronology?: ChronologyStep[];
  source_label: string;
  citation_verified?: boolean;
  download_txt_url: string | null;
  download_pdf_url: string | null;
  relevance_score: number | null;
}

export interface CaseSearchResponse {
  engine: 'nyayasetu' | 'gemini';
  query: string;
  analysis: string;
  needs_clarification?: boolean;
  clarification_prompts?: string[];
  guide_what_it_looks_like?: string | null;
  guide_what_to_do_now?: string[];
  guide_what_law_says?: string | null;
  guide_when_to_get_lawyer?: string | null;
  urgent_helpline?: string | null;
  read_aloud_plain_text?: string | null;
  coverage_disclaimer?: string | null;
  applicable_sections: string[];
  statutes: StatuteMatch[];
  cases: CourtCaseDossier[];
  total_sources_searched: number;
  downloadable_papers_count: number;
  latency_ms: number;
  notice: string | null;
  transcript?: string | null;
  asr_provider?: string | null;
  detected_language?: string | null;
  translated_query?: string | null;
  fallback_trace?: string[];
}

export interface CorpusStatsResponse {
  total_judgments: number;
  total_statute_sections: number;
  total_downloadable_files: number;
  years_covered: string;
  gemini_configured: boolean;
  supreme_court_count?: number;
  high_court_count?: number;
  newest_judgment_date?: string | null;
  last_synced_at?: string | null;
}

const API_BASE = import.meta.env.VITE_API_BASE || '/api';

class ApiClient {
  private accessToken: string | null = localStorage.getItem('nyaya_access_token');
  private refreshToken: string | null = localStorage.getItem('nyaya_refresh_token');

  setTokens(pair: TokenPair | null) {
    if (!pair) {
      this.accessToken = null;
      this.refreshToken = null;
      localStorage.removeItem('nyaya_access_token');
      localStorage.removeItem('nyaya_refresh_token');
      localStorage.removeItem('nyaya_user');
      return;
    }
    this.accessToken = pair.access_token;
    this.refreshToken = pair.refresh_token;
    localStorage.setItem('nyaya_access_token', pair.access_token);
    localStorage.setItem('nyaya_refresh_token', pair.refresh_token);
    localStorage.setItem('nyaya_user', JSON.stringify(pair.user));
  }

  getStoredUser(): UserPublic | null {
    const raw = localStorage.getItem('nyaya_user');
    if (!raw) return null;
    try {
      return JSON.parse(raw) as UserPublic;
    } catch {
      return null;
    }
  }

  private async request<T>(path: string, init: RequestInit = {}, retry = true): Promise<T> {
    const headers = new Headers(init.headers || {});
    if (this.accessToken) {
      headers.set('Authorization', `Bearer ${this.accessToken}`);
    }
    if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }

    const res = await fetch(`${API_BASE}${path}`, { ...init, headers });

    if (res.status === 401 && retry && this.refreshToken) {
      const ok = await this.tryRefresh();
      if (ok) return this.request<T>(path, init, false);
      this.setTokens(null);
    }

    if (!res.ok) {
      let msg = `Request failed (${res.status})`;
      try {
        const errBody = await res.json();
        msg = errBody.message || errBody.detail || msg;
      } catch {
        // non-json error fallback
      }
      throw new Error(msg);
    }
    return (await res.json()) as T;
  }

  private async tryRefresh(): Promise<boolean> {
    if (!this.refreshToken) return false;
    try {
      const res = await fetch(`${API_BASE}/auth/refresh`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ refresh_token: this.refreshToken }),
      });
      if (!res.ok) return false;
      const pair = (await res.json()) as TokenPair;
      this.setTokens(pair);
      return true;
    } catch {
      return false;
    }
  }

  async signup(full_name: string, email: string, password: string): Promise<TokenPair> {
    const res = await fetch(`${API_BASE}/auth/signup`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ full_name, email, password }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.message || err.detail || 'Sign up failed');
    }
    const pair = (await res.json()) as TokenPair;
    this.setTokens(pair);
    return pair;
  }

  async login(email: string, password: string): Promise<TokenPair> {
    const res = await fetch(`${API_BASE}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.message || err.detail || 'Login failed');
    }
    const pair = (await res.json()) as TokenPair;
    this.setTokens(pair);
    return pair;
  }

  getCorpusStats(): Promise<CorpusStatsResponse> {
    return this.request<CorpusStatsResponse>('/corpus/stats');
  }

  searchNyayaSetu(
    query: string,
    top_k = 6,
    language = 'auto',
    court_filter: 'all' | 'supreme_court' | 'high_court' = 'all',
    state_filter = 'all',
  ): Promise<CaseSearchResponse> {
    return this.request<CaseSearchResponse>('/search/nyayasetu', {
      method: 'POST',
      body: JSON.stringify({ query, top_k, language, court_filter, state_filter }),
    });
  }

  searchGemini(query: string, geminiApiKey?: string, top_k = 5, language = 'auto'): Promise<CaseSearchResponse> {
    const headers: Record<string, string> = {};
    if (geminiApiKey?.trim()) {
      headers['X-Gemini-Api-Key'] = geminiApiKey.trim();
    }
    return this.request<CaseSearchResponse>('/search/gemini', {
      method: 'POST',
      headers,
      body: JSON.stringify({ query, top_k, language }),
    });
  }

  searchVoice(
    audioBlob: Blob,
    filename: string,
    engine: 'nyayasetu' | 'gemini',
    geminiApiKey?: string,
    top_k = 6,
    language = 'auto',
    court_filter: 'all' | 'supreme_court' | 'high_court' = 'all',
    state_filter = 'all',
  ): Promise<CaseSearchResponse> {
    const form = new FormData();
    form.append('audio', audioBlob, filename);
    form.append('engine', engine);
    form.append('top_k', String(top_k));
    form.append('language', language);
    form.append('court_filter', court_filter);
    form.append('state_filter', state_filter);
    const headers: Record<string, string> = {};
    if (geminiApiKey?.trim()) {
      headers['X-Gemini-Api-Key'] = geminiApiKey.trim();
    }
    return this.request<CaseSearchResponse>('/search/voice', {
      method: 'POST',
      headers,
      body: form,
    });
  }

  async synthesizeTTS(
    text: string,
    language: 'te' | 'hi' | 'en',
    tts_engine: 'auto' | 'mms' | 'neural' = 'auto',
  ): Promise<{ blob: Blob; provider: string; translatedText: string | null }> {
    const headers = new Headers({ 'Content-Type': 'application/json' });
    if (this.accessToken) {
      headers.set('Authorization', `Bearer ${this.accessToken}`);
    }
    const res = await fetch(`${API_BASE}/voice/tts`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ text: text.slice(0, 2400), language, tts_engine }),
    });
    if (!res.ok) {
      throw new Error(`TTS failed (${res.status})`);
    }
    const blob = await res.blob();
    const provider = res.headers.get('X-TTS-Provider') || 'tts';
    const b64 = res.headers.get('X-Translated-Text-B64');
    let translatedText: string | null = null;
    if (b64) {
      try {
        const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
        translatedText = new TextDecoder('utf-8').decode(bytes);
      } catch {
        translatedText = null;
      }
    }
    return { blob, provider, translatedText };
  }

  getCaseById(caseId: string): Promise<CourtCaseDossier> {
    return this.request<CourtCaseDossier>(`/cases/${encodeURIComponent(caseId)}`);
  }

  lookupStatutes(q: string, limit = 4): Promise<StatuteMatch[]> {
    return this.request<StatuteMatch[]>(`/statutes/lookup?q=${encodeURIComponent(q)}&limit=${limit}`);
  }
}

export const api = new ApiClient();
