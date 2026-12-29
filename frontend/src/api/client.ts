/** NyayaSetu API Client with JWT access/refresh handling and typed Module 1-4 calls. */

export type UserRole = 'student' | 'faculty' | 'admin';

export interface UserPublic {
  id: string;
  email: string;
  full_name: string;
  role: UserRole;
}

export interface TokenPair {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
  user: UserPublic;
}

export interface TextQueryResponse {
  explanation: string;
  applicable_sections: string[];
  landmark_case: string;
  memory_hook: string;
}

export interface AudioEvaluationResponse {
  transcript: string;
  reasoning_score: number;
  structure_score: number;
  citation_accuracy: number;
  feedback: string[];
}

export interface VideoLectureResponse {
  summary: string;
  mcqs: Array<{
    question: string;
    options: string[];
    answer: string;
    timestamp: string;
  }>;
}

export interface JudgmentPageResponse {
  parties: string[];
  issue: string | null;
  ratio: string | null;
  final_order: string | null;
}

export interface RetrievedChunk {
  chunk_id: string;
  source_id: string;
  source_type: string;
  file_format: string;
  title: string;
  citation_ref: string;
  code_era: string;
  speaker_role: string;
  score: number;
  text: string;
}

export interface RAGQueryResponse {
  answer: string;
  grounded: boolean;
  abstained: boolean;
  citations: string[];
  offence_era_applied: string;
  retrieved_chunks: RetrievedChunk[];
  sources: string[];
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

  async request<T>(path: string, init: RequestInit = {}, retryRefresh = true): Promise<T> {
    const headers = new Headers(init.headers || {});
    if (this.accessToken) {
      headers.set('Authorization', `Bearer ${this.accessToken}`);
    }
    if (!(init.body instanceof FormData) && !headers.has('Content-Type') && init.body) {
      headers.set('Content-Type', 'application/json');
    }

    const res = await fetch(`${API_BASE}${path}`, { ...init, headers });

    if (res.status === 401 && retryRefresh && this.refreshToken && !path.startsWith('/auth/')) {
      const refRes = await fetch(`${API_BASE}/auth/refresh`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ refresh_token: this.refreshToken }),
      });
      if (refRes.ok) {
        const pair = (await refRes.json()) as TokenPair;
        this.setTokens(pair);
        return this.request<T>(path, init, false);
      }
      this.setTokens(null);
    }

    const data = await res.json().catch(() => ({ message: `HTTP ${res.status}` }));
    if (!res.ok) {
      throw new Error(data.message || data.detail || `Request failed (${res.status})`);
    }
    return data as T;
  }

  async login(email: string, password: string): Promise<TokenPair> {
    const pair = await this.request<TokenPair>(
      '/auth/login',
      { method: 'POST', body: JSON.stringify({ email, password }) },
      false,
    );
    this.setTokens(pair);
    return pair;
  }

  healthAll() {
    return this.request<Record<string, unknown>>('/health/all');
  }

  askText(question: string, language = 'en', offence_date?: string) {
    return this.request<TextQueryResponse>('/m1/text', {
      method: 'POST',
      body: JSON.stringify({ question, language, offence_date: offence_date || null }),
    });
  }

  submitAudioViva(file: Blob, filename: string, mootPrompt: string, language = 'en') {
    const fd = new FormData();
    fd.append('file', file, filename);
    fd.append('moot_prompt', mootPrompt);
    fd.append('language', language);
    return this.request<AudioEvaluationResponse>('/m1/audio', { method: 'POST', body: fd });
  }

  analyzeVideo(file: File, numMcqs = 4, language = 'en') {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('num_mcqs', String(numMcqs));
    fd.append('language', language);
    return this.request<VideoLectureResponse>('/m1/video', { method: 'POST', body: fd });
  }

  readJudgmentPage(file: File) {
    const fd = new FormData();
    fd.append('file', file);
    return this.request<JudgmentPageResponse>('/m1/image', { method: 'POST', body: fd });
  }

  getAllVivaScores() {
    return this.request<{ count: number; scores: Array<Record<string, unknown>> }>('/m1/viva/scores');
  }

  getMyVivaScores() {
    return this.request<{ count: number; scores: Array<Record<string, unknown>> }>('/m1/viva/my-scores');
  }

  queryRag(payload: {
    question: string;
    top_k?: number;
    offence_date?: string | null;
    speaker_filter?: 'court_and_statute' | 'all' | 'counsel_only';
  }) {
    return this.request<RAGQueryResponse>('/m3/query', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  verifyCitation(citation: string) {
    return this.request<{
      query: string;
      verified: boolean;
      matched_citations: string[];
      supporting_chunks: RetrievedChunk[];
    }>(`/m3/verify-citation?citation=${encodeURIComponent(citation)}`);
  }

  listRagSources() {
    return this.request<{ total_chunks: number; total_sources: number; sources: Array<Record<string, unknown>> }>(
      '/m3/sources',
    );
  }

  uploadAdminSource(file: File, sourceType: string, title: string, citationRef: string, codeEra: string) {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('source_type', sourceType);
    fd.append('title', title);
    fd.append('citation_ref', citationRef);
    fd.append('code_era', codeEra);
    return this.request<Record<string, unknown>>('/m3/admin/sources', { method: 'POST', body: fd });
  }

  m2Status() {
    return this.request<Record<string, unknown>>('/m2/models');
  }

  m2Classify(query: string) {
    return this.request<{
      domain: string;
      domain_confidence: number;
      predicted_provision: string;
      top_provisions: Array<{ provision: string; probability: number }>;
    }>('/m2/classify', { method: 'POST', body: JSON.stringify({ query }) });
  }

  m2CounterArg(payload: {
    petitioner_submission: string;
    temperature: number;
    top_k: number;
    top_p: number;
  }) {
    return this.request<{ counter_argument: string; disclaimer: string }>('/m2/counter-argument', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  m2Summarize(judgment_excerpt: string) {
    return this.request<{
      issue: string;
      ratio: string;
      decision: string;
      raw_structured_text: string;
    }>('/m2/summarize', { method: 'POST', body: JSON.stringify({ judgment_excerpt }) });
  }

  m4Status() {
    return this.request<Record<string, unknown>>('/m4/status');
  }

  m4Critique(topic: string, statute: string, student_argument: string) {
    return this.request<{
      strengths: string[];
      gaps: string[];
      missing_precedent: string;
      faculty_rubric_score: number;
      model_mode: string;
    }>('/m4/critique', { method: 'POST', body: JSON.stringify({ topic, statute, student_argument }) });
  }

  m4Compare(topic: string, statute: string, student_argument: string) {
    return this.request<{
      base_critique: {
        strengths: string[];
        gaps: string[];
        missing_precedent: string;
        faculty_rubric_score: number;
        model_mode: string;
      };
      finetuned_critique: {
        strengths: string[];
        gaps: string[];
        missing_precedent: string;
        faculty_rubric_score: number;
        model_mode: string;
      };
    }>('/m4/compare', { method: 'POST', body: JSON.stringify({ topic, statute, student_argument }) });
  }
}

export const api = new ApiClient();
