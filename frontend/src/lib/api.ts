const API_BASE = '/api'
const USER_ID = 'voxdub-local-user'

export interface Project {
  id: string
  owner_id: string
  name: string
  description: string | null
  source_language: string
  target_language: string
  status: 'created' | 'uploaded' | 'processing' | 'completed' | 'failed'
  created_at: string
  updated_at: string
}

export interface CreateProjectInput {
  name: string
  description?: string
  source_language: string
  target_language: string
}

export interface MediaUpload {
  id: string
  project_id: string
  filename: string
  file_type: string
  mime_type: string | null
  size_bytes: number
  created_at: string
}

export interface UploadResult {
  message: string
  media_id: string
  project_id: string
  filename: string
  size_bytes: number
}

export interface VideoExport {
  id: string
  project_id: string
  file_type: string
  file_size: number
  status: string
  created_at: string
  download_url: string
}

export interface VideoPreview {
  id: string
  project_id: string
  file_size: number
  duration: number
  voice_segment_count: number
  status: string
  created_at: string
  playback_url: string
  approval_url: string
}

export interface PreviewApprovalResult {
  export_id: string
  project_id: string
  file_size: number
  status: string
  download_url: string
}

export interface ProcessingJob {
  id: string
  owner_id: string
  project_id: string
  job_type: 'transcribe' | 'translate' | 'generate_voice' | 'render' | 'full_dubbing'
  status: string
  progress: number
  error_message: string | null
  attempts: number
  max_attempts: number
  locked_by: string | null
  locked_until: string | null
  created_at: string
  updated_at: string
}

export interface TranscriptSegment {
  id: string
  project_id: string
  segment_index: number
  start_time: number
  end_time: number
  text: string
  speaker_id: string | null
  language: string
  created_at: string
}

export interface TranslationSegment {
  id: string
  project_id: string
  transcript_segment_id: string | null
  segment_index: number
  start_time: number
  end_time: number
  source_text: string
  translated_text: string
  source_language: string
  target_language: string
  created_at: string
}

export interface VoiceAssignment {
  id: string
  project_id: string
  speaker_id: string
  speaker_name: string
  provider: 'piper' | 'supertonic'
  voice_id: string
  voice_name: string
  language: string
  is_active: boolean
  speed: number
  created_at: string
}

export interface VoiceSegment {
  id: string
  project_id: string
  translation_segment_id: string
  segment_index: number
  speaker_id: string
  start_time: number
  end_time: number
  duration: number
  provider: string
  voice_id: string
  sample_rate: number
  audio_available: boolean
  audio_url: string
  created_at: string
}

export interface VoiceAssignmentInput {
  speaker_id: string
  speaker_name: string
  provider: 'piper' | 'supertonic'
  voice_id: string
  voice_name: string
  language?: string
  speed?: number
}

export interface VoiceCatalogEntry {
  id: string
  name: string
  provider: 'piper' | 'supertonic'
  language: string
  voice_type: 'male' | 'female' | 'unknown'
  available: boolean
}

async function request<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const isFormData =
    typeof FormData !== 'undefined' && options.body instanceof FormData

  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      'X-Voxdub-User': USER_ID,
      ...(options.body && !isFormData
        ? { 'Content-Type': 'application/json' }
        : {}),
      ...options.headers,
    },
  })

  if (!response.ok) {
    const message = await response.text()
    throw new Error(message || `Request failed (${response.status})`)
  }

  if (response.status === 204) {
    return undefined as T
  }

  return response.json() as Promise<T>
}

export const api = {
  getPreviews: (projectId: string) =>
    request<VideoPreview[]>(
      `/projects/${encodeURIComponent(projectId)}/previews`,
    ),

  getPreviewBlob: async (projectId: string, previewId: string) => {
    const response = await fetch(
      `${API_BASE}/projects/${encodeURIComponent(projectId)}/previews/${encodeURIComponent(previewId)}/play`,
      {
        headers: {
          'X-Voxdub-User': USER_ID,
      },
    })

    if (!response.ok) {
      const message = await response.text()
      throw new Error(message || `Preview loading failed (${response.status})`)
    }

    return response.blob()
  },

  approvePreview: (projectId: string, previewId: string) =>
    request<PreviewApprovalResult>(
      `/projects/${encodeURIComponent(projectId)}/previews/${encodeURIComponent(previewId)}/approve`,
      { method: 'POST' },
    ),

  getExports: (projectId: string) =>
    request<VideoExport[]>(
      `/projects/${encodeURIComponent(projectId)}/exports`,
    ),

  getExportBlob: async (projectId: string, exportId: string) => {
    const response = await fetch(
      `${API_BASE}/projects/${encodeURIComponent(projectId)}/exports/${encodeURIComponent(exportId)}/download`,
      {
        headers: {
          'X-Voxdub-User': USER_ID,
        },
      },
    )

    if (!response.ok) {
      const message = await response.text()
      throw new Error(message || `Export download failed (${response.status})`)
    }

    return response.blob()
  },

  getProjects: () => request<Project[]>('/projects'),

  createProject: (input: CreateProjectInput) =>
    request<Project>('/projects', {
      method: 'POST',
      body: JSON.stringify(input),
    }),

  getProject: (projectId: string) =>
    request<Project>(`/projects/${encodeURIComponent(projectId)}`),

  deleteProject: (projectId: string) =>
    request<void>(`/projects/${encodeURIComponent(projectId)}`, {
      method: 'DELETE',
    }),

  uploadVideo: (projectId: string, file: File) => {
    const formData = new FormData()
    formData.append('file', file)

    return request<UploadResult>(
      `/projects/${encodeURIComponent(projectId)}/uploads`,
      {
        method: 'POST',
        body: formData,
      },
    )
  },

  getUploads: (projectId: string) =>
    request<MediaUpload[]>(
      `/projects/${encodeURIComponent(projectId)}/uploads`,
    ),

  deleteUpload: (projectId: string, mediaId: string) =>
    request<{ message: string; media_id: string }>(
      `/projects/${encodeURIComponent(projectId)}/uploads/${encodeURIComponent(mediaId)}`,
      { method: 'DELETE' },
    ),

  getVideoBlob: async (projectId: string, mediaId: string) => {
    const response = await fetch(
      `${API_BASE}/projects/${encodeURIComponent(projectId)}/uploads/${encodeURIComponent(mediaId)}/stream`,
      {
        headers: {
          'X-Voxdub-User': USER_ID,
        },
      },
    )

    if (!response.ok) {
      const message = await response.text()
      throw new Error(message || `Video loading failed (${response.status})`)
    }

    return response.blob()
  },

  createJob: (
    projectId: string,
    jobType: ProcessingJob['job_type'],
  ) =>
    request<ProcessingJob>(
      `/projects/${encodeURIComponent(projectId)}/jobs`,
      {
        method: 'POST',
        body: JSON.stringify({ job_type: jobType }),
      },
    ),

  getJobs: (projectId: string) =>
    request<ProcessingJob[]>(
      `/projects/${encodeURIComponent(projectId)}/jobs`,
    ),

  getTranscript: (projectId: string) =>
  request<TranscriptSegment[]>(
    `/projects/${encodeURIComponent(projectId)}/transcript`,
  ),

  startTranslation: (projectId: string) =>
    request<ProcessingJob>(
      `/projects/${encodeURIComponent(projectId)}/translate`,
      { method: 'POST' },
    ),

  getTranslations: (projectId: string) =>
    request<TranslationSegment[]>(
      `/projects/${encodeURIComponent(projectId)}/translations`,
    ),

  getVoices: (projectId: string) =>
    request<VoiceAssignment[]>(
      `/projects/${encodeURIComponent(projectId)}/voices`,
    ),

  getVoiceCatalog: () =>
    request<VoiceCatalogEntry[]>('/voices/catalog'),

  getVoicePreviewBlob: async (voiceId: string) => {
    const response = await fetch(
      `${API_BASE}/voices/${encodeURIComponent(voiceId)}/preview`,
    )

    if (!response.ok) {
      const message = await response.text()
      throw new Error(message || `Voice preview failed (${response.status})`)
    }

    return response.blob()
  },

  assignVoice: (
    projectId: string,
    input: VoiceAssignmentInput,
  ) =>
    request<VoiceAssignment>(
      `/projects/${encodeURIComponent(projectId)}/voices`,
      {
        method: 'POST',
        body: JSON.stringify(input),
      },
    ),

  startVoiceGeneration: (projectId: string) =>
    request<ProcessingJob>(
      `/projects/${encodeURIComponent(projectId)}/generate-voice`,
      { method: 'POST' },
    ),

  getVoiceSegments: (projectId: string) =>
    request<VoiceSegment[]>(
      `/projects/${encodeURIComponent(projectId)}/voice-segments`,
    ),

  regenerateVoiceSegment: (projectId: string, translationSegmentId: string) =>
    request<ProcessingJob>(
      `/projects/${encodeURIComponent(projectId)}/voice-segments/${encodeURIComponent(translationSegmentId)}/regenerate`,
      { method: 'POST' },
    ),

  getVoiceAudioBlob: async (projectId: string, segmentId: string) => {
    const response = await fetch(
      `${API_BASE}/projects/${encodeURIComponent(projectId)}/voice-segments/${encodeURIComponent(segmentId)}/audio`,
      {
        headers: {
          'X-Voxdub-User': USER_ID,
        },
      },
    )

    if (!response.ok) {
      const message = await response.text()
      throw new Error(message || `Audio loading failed (${response.status})`)
    }

    return response.blob()
  },
}
