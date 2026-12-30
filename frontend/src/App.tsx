import { useCallback, useEffect, useState, useRef} from 'react'
import {
  AudioWaveform,
  Plus,
  Video,
  Languages,
  Sparkles,
  Clock3,
  Trash2,
  RefreshCw,
  Film,
  X,
  ArrowLeft,
  Upload,
  FileVideo,
  Play,
  Mic,
  CheckCircle2,
  AlertCircle,
  Home,
  Settings as SettingsIcon,
  ShieldCheck,
} from 'lucide-react'
import {
  api,
  type Project,
  type MediaUpload,
  type ProcessingJob,
  type TranscriptSegment,
  type TranslationSegment,
  type VoiceAssignment,
  type VoiceSegment,
  type VoiceCatalogEntry,
  type VideoExport,
  type VideoPreview,
} from './lib/api'
import './App.css'

const languages = [
  { value: 'auto', label: 'Auto detect' },
  { value: 'en', label: 'English' },
  { value: 'hi', label: 'Hindi' },
  { value: 'bn', label: 'Bengali' },
  { value: 'ta', label: 'Tamil' },
  { value: 'te', label: 'Telugu' },
  { value: 'mr', label: 'Marathi' },
  { value: 'gu', label: 'Gujarati' },
  { value: 'kn', label: 'Kannada' },
  { value: 'ml', label: 'Malayalam' },
  { value: 'pa', label: 'Punjabi' },
  { value: 'es', label: 'Spanish' },
  { value: 'fr', label: 'French' },
  { value: 'de', label: 'German' },
  { value: 'ja', label: 'Japanese' },
]

function languageName(code: string) {
  return languages.find((language) => language.value === code)?.label ?? code
}

function formatBytes(bytes: number) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function formatDate(value: string) {
  return new Date(value).toLocaleString()
}

function VoiceSegmentPlayer({
  projectId,
  segment,
}: {
  projectId: string
  segment: VoiceSegment
}) {
  const [audioUrl, setAudioUrl] = useState<string | null>(null)
  const [loadingAudio, setLoadingAudio] = useState(false)
  const [audioError, setAudioError] = useState('')

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl)
    }
  }, [audioUrl])

  async function handleLoadAudio() {
    if (audioUrl || loadingAudio) return

    setLoadingAudio(true)
    setAudioError('')

    try {
      const blob = await api.getVoiceAudioBlob(projectId, segment.id)
      setAudioUrl(URL.createObjectURL(blob))
    } catch (err) {
      setAudioError(
        err instanceof Error ? err.message : 'Could not load audio.',
      )
    } finally {
      setLoadingAudio(false)
    }
  }

  return (
    <div className="voice-audio-player">
      {segment.audio_available && (
        <>
          {!audioUrl && (
            <button
              type="button"
              className="primary-button"
              onClick={() => void handleLoadAudio()}
              disabled={loadingAudio}
            >
              {loadingAudio ? 'Loading audio…' : 'Load audio'}
            </button>
          )}

          {audioUrl && (
            <audio controls preload="none" src={audioUrl}>
              Your browser does not support audio playback.
            </audio>
          )}
        </>
      )}

      {audioError && <p className="hint-text">{audioError}</p>}
    </div>
  )
}


function VoiceLibrary() {
  const [catalog, setCatalog] = useState<VoiceCatalogEntry[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState<'all' | 'female' | 'male'>('all')
  const [previewId, setPreviewId] = useState<string | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [previewLoading, setPreviewLoading] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false

    api.getVoiceCatalog()
      .then((voices) => {
        if (!cancelled) setCatalog(voices.filter((voice) => voice.available))
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Could not load voices.')
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })

    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  async function handlePreview(voice: VoiceCatalogEntry) {
    if (previewLoading) return

    setPreviewLoading(voice.id)
    setError('')
    setPreviewId(null)

    try {
      const blob = await api.getVoicePreviewBlob(voice.id)
      const url = URL.createObjectURL(blob)
      setPreviewUrl((previous) => {
        if (previous) URL.revokeObjectURL(previous)
        return url
      })
      setPreviewId(voice.id)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Voice preview failed.')
    } finally {
      setPreviewLoading(null)
    }
  }

  const visibleVoices = catalog.filter(
    (voice) => filter === 'all' || voice.voice_type === filter,
  )

  return (
    <div className="content voice-library-content">
      <div className="workspace-header">
        <div className="eyebrow">VOICE LIBRARY</div>
        <h1>All Voices</h1>
        <p>Explore and listen to available Hindi AI voices.</p>
      </div>

      <div className="voice-library-toolbar">
        <div className="voice-filter-group" aria-label="Filter voices">
          {(['all', 'female', 'male'] as const).map((value) => (
            <button
              key={value}
              type="button"
              className={filter === value ? 'primary-button' : 'secondary-button'}
              onClick={() => setFilter(value)}
            >
              {value === 'all' ? 'All voices' : value === 'female' ? 'Female' : 'Male'}
            </button>
          ))}
        </div>
        <span className="hint-text">{visibleVoices.length} voices available</span>
      </div>

      {error && <div className="error-message" role="alert">{error}</div>}

      {loading ? (
        <div className="empty-state">
          <RefreshCw size={24} className="spinning" />
          <strong>Loading voice catalogue…</strong>
        </div>
      ) : visibleVoices.length === 0 ? (
        <div className="empty-state">
          <Mic size={24} />
          <strong>No voices found</strong>
        </div>
      ) : (
        <div className="voice-library-grid">
          {visibleVoices.map((voice) => (
            <article className="voice-library-card" key={voice.id}>
              <div className="voice-card-heading">
                <span className="step-icon"><Mic size={20} /></span>
                <span className="voice-type-label">
                  {voice.voice_type === 'female' ? 'Female-sounding' : 'Male-sounding'}
                </span>
              </div>
              <h3>{voice.name}</h3>
              <p>{voice.provider === 'supertonic' ? 'Supertonic' : 'Piper'} · Hindi</p>
              <button
                type="button"
                className="primary-button"
                onClick={() => void handlePreview(voice)}
                disabled={previewLoading !== null}
              >
                {previewLoading === voice.id ? (
                  <><RefreshCw size={15} className="spinning" /> Generating…</>
                ) : (
                  <><Play size={15} /> Play preview</>
                )}
              </button>
              {previewId === voice.id && previewUrl && (
                <audio className="voice-preview-audio" controls autoPlay src={previewUrl}>
                  Your browser does not support audio playback.
                </audio>
              )}
            </article>
          ))}
        </div>
      )}

      <footer className="footer">
        <span>VOXDUB STUDIO</span>
        <span>All available Hindi voices</span>
      </footer>
    </div>
  )
}

function App() {
  const [projects, setProjects] = useState<Project[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [showCreate, setShowCreate] = useState(false)
  const [creating, setCreating] = useState(false)
  const [deleting, setDeleting] = useState<string | null>(null)
  const [projectName, setProjectName] = useState('')
  const [sourceLanguage, setSourceLanguage] = useState('auto')
  const [targetLanguage, setTargetLanguage] = useState('hi')
  const [description, setDescription] = useState('')

  const [activePage, setActivePage] = useState<'home' | 'projects' | 'voices' | 'settings'>('home')
  const [activeProject, setActiveProject] = useState<Project | null>(null)
  const [media, setMedia] = useState<MediaUpload[]>([])
  const [selectedMediaId, setSelectedMediaId] = useState<string | null>(null)
  const [videoUrl, setVideoUrl] = useState<string | null>(null)
  const [videoLoading, setVideoLoading] = useState(false)

  const [jobs, setJobs] = useState<ProcessingJob[]>([])
  const [transcript, setTranscript] = useState<TranscriptSegment[]>([])
  const [translations, setTranslations] = useState<TranslationSegment[]>([])
  const [voices, setVoices] = useState<VoiceAssignment[]>([])
  const [voiceCatalog, setVoiceCatalog] = useState<VoiceCatalogEntry[]>([])
  const [selectedSpeakerVoices, setSelectedSpeakerVoices] = useState<Record<string, string>>({})
  const [savingSpeakerVoice, setSavingSpeakerVoice] = useState<string | null>(null)
  const [voiceSegments, setVoiceSegments] = useState<VoiceSegment[]>([])
  const [regeneratingVoiceSegmentId, setRegeneratingVoiceSegmentId] = useState<string | null>(null)
  const [voiceAudioRevision, setVoiceAudioRevision] = useState(0)
  const [exports, setExports] = useState<VideoExport[]>([])
  const [previews, setPreviews] = useState<VideoPreview[]>([])
  const [loadedPreviewId, setLoadedPreviewId] = useState<string | null>(null)
  const [reviewedPreviewId, setReviewedPreviewId] = useState<string | null>(null)
  const previewWatchRef = useRef({ previewId: null as string | null, lastTime: 0, watched: 0 })
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [loadingPreview, setLoadingPreview] = useState(false)
  const [approvingPreview, setApprovingPreview] = useState(false)
  const [startingRender, setStartingRender] = useState(false)
  const [downloadingExport, setDownloadingExport] = useState<string | null>(null)
  const [startingTranslation, setStartingTranslation] = useState(false)
  const [startingVoiceGeneration, setStartingVoiceGeneration] = useState(false)
  const [workspaceLoading, setWorkspaceLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [startingTranscription, setStartingTranscription] = useState(false)
  const [deletingMedia, setDeletingMedia] = useState<string | null>(null)
  const [workspaceError, setWorkspaceError] = useState('')
  const [workspaceMessage, setWorkspaceMessage] = useState('')

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  async function handleLoadPreview(preview: VideoPreview) {
    if (!activeProject || loadingPreview) return

    setLoadingPreview(true)
    setWorkspaceError('')
    setLoadedPreviewId(null)
    setReviewedPreviewId(null)
    previewWatchRef.current = { previewId: preview.id, lastTime: 0, watched: 0 }

    try {
      const blob = await api.getPreviewBlob(activeProject.id, preview.id)
      const url = URL.createObjectURL(blob)
      setPreviewUrl((previous) => {
        if (previous) URL.revokeObjectURL(previous)
        return url
      })
      setLoadedPreviewId(preview.id)
    } catch (err) {
      setWorkspaceError(
        err instanceof Error ? err.message : 'Could not load dubbed preview.',
      )
    } finally {
      setLoadingPreview(false)
    }
  }

  async function handleApprovePreview(preview: VideoPreview) {
    if (!activeProject || approvingPreview) return
    if (reviewedPreviewId !== preview.id) {
      setWorkspaceError('Please watch the complete dubbed preview before approving export.')
      return
    }

    if (!window.confirm('Approve this dubbed preview and create the final MP4 export?')) {
      return
    }

    setApprovingPreview(true)
    setWorkspaceError('')

    try {
      await api.approvePreview(activeProject.id, preview.id)
      await loadWorkspace(activeProject.id)
      setWorkspaceMessage('Preview approved. Final MP4 export is ready.')
    } catch (err) {
      setWorkspaceError(
        err instanceof Error ? err.message : 'Could not approve preview.',
      )
    } finally {
      setApprovingPreview(false)
    }
  }

  const selectedMedia = media.find((item) => item.id === selectedMediaId)

  const detectedSpeakers = Array.from(
    new Set(
      transcript
        .map((segment) => segment.speaker_id)
        .filter((speakerId): speakerId is string => Boolean(speakerId)),
    ),
  ).sort()

  const loadProjects = useCallback(async () => {
    setLoading(true)
    setError('')

    try {
      setProjects(await api.getProjects())
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load projects.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let cancelled = false

    async function fetchInitialProjects() {
      try {
        const result = await api.getProjects()
        if (!cancelled) setProjects(result)
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error ? err.message : 'Could not load projects.',
          )
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    void fetchInitialProjects()

    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    return () => {
      if (videoUrl) {
        URL.revokeObjectURL(videoUrl)
      }
    }
  }, [videoUrl])

  const loadWorkspace = useCallback(async (projectId: string) => {
    setWorkspaceLoading(true)
    setWorkspaceError('')

    try {
      const [
        project,
        uploads,
        projectJobs,
        projectTranscript,
        projectTranslations,
        projectVoices,
        projectVoiceSegments,
        projectExports,
        projectPreviews,
        availableVoiceCatalog,
      ] = await Promise.all([
        api.getProject(projectId),
        api.getUploads(projectId),
        api.getJobs(projectId),
        api.getTranscript(projectId),
        api.getTranslations(projectId),
        api.getVoices(projectId),
        api.getVoiceSegments(projectId),
        api.getExports(projectId),
        api.getPreviews(projectId),
        api.getVoiceCatalog(),
      ])

      setActiveProject(project)
      setMedia(uploads)
      setJobs(projectJobs)
      setTranscript(projectTranscript)
      setTranslations(projectTranslations)
      setVoices(projectVoices)
      setVoiceCatalog(availableVoiceCatalog)
      setVoiceSegments(projectVoiceSegments)
      setExports(projectExports)
      setPreviews(projectPreviews)
    } catch (err) {
      setWorkspaceError(
        err instanceof Error ? err.message : 'Could not load project.',
      )
    } finally {
      setWorkspaceLoading(false)
    }
  }, [])

  async function openProject(project: Project) {
    setActivePage('projects')
    setVideoUrl(null)
    setPreviewUrl(null)
    setPreviews([])
    setSelectedMediaId(null)
    setActiveProject(project)
    setMedia([])
    setJobs([])
    setTranscript([])
    setTranslations([])
    setVoices([])
    setVoiceSegments([])
    setExports([])
    setStartingTranslation(false)
    setWorkspaceMessage('')
    setWorkspaceError('')

    await loadWorkspace(project.id)
  }

  function closeProject() {
    setActivePage('projects')
    setVideoUrl(null)
    setPreviewUrl(null)
    setPreviews([])
    setSelectedMediaId(null)
    setVideoLoading(false)
    setActiveProject(null)
    setMedia([])
    setJobs([])
    setTranscript([])
    setTranslations([])
    setVoices([])
    setVoiceSegments([])
    setExports([])
    setStartingTranslation(false)
    setStartingRender(false)
    setWorkspaceError('')
    setWorkspaceMessage('')

    void loadProjects()
  }

  async function handleSelectVideo(item: MediaUpload) {
    if (!activeProject) return

    setSelectedMediaId(item.id)
    setVideoLoading(true)
    setWorkspaceError('')
    setVideoUrl(null)

    try {
      const blob = await api.getVideoBlob(activeProject.id, item.id)
      const url = URL.createObjectURL(blob)
      setVideoUrl(url)
    } catch (err) {
      setWorkspaceError(
        err instanceof Error ? err.message : 'Could not load video.',
      )
    } finally {
      setVideoLoading(false)
    }
  }

  async function handleCreate(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!projectName.trim()) return

    setCreating(true)
    setError('')

    try {
      const project = await api.createProject({
        name: projectName.trim(),
        description: description.trim() || undefined,
        source_language: sourceLanguage,
        target_language: targetLanguage,
      })

      setProjects((current) => [project, ...current])
      setProjectName('')
      setDescription('')
      setSourceLanguage('auto')
      setTargetLanguage('hi')
      setShowCreate(false)

      await openProject(project)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not create project.')
    } finally {
      setCreating(false)
    }
  }

  async function handleDelete(project: Project) {
    if (!window.confirm(`Delete "${project.name}"? This cannot be undone.`)) {
      return
    }

    setDeleting(project.id)
    setError('')

    try {
      await api.deleteProject(project.id)
      setProjects((current) =>
        current.filter((item) => item.id !== project.id),
      )
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not delete project.')
    } finally {
      setDeleting(null)
    }
  }

  async function handleUpload(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    event.target.value = ''

    if (!file || !activeProject) return

    const extension = file.name.split('.').pop()?.toLowerCase()

    if (!extension || !['mp4', 'mov', 'mkv'].includes(extension)) {
      setWorkspaceError('Choose an MP4, MOV, or MKV video.')
      return
    }

    if (file.size > 500 * 1024 * 1024) {
      setWorkspaceError('Video must be 500 MB or smaller.')
      return
    }

    setUploading(true)
    setWorkspaceError('')
    setWorkspaceMessage('Uploading video and validating its contents…')

    try {
      const result = await api.uploadVideo(activeProject.id, file)
      setWorkspaceMessage(`Uploaded ${result.filename} successfully.`)
      await loadWorkspace(activeProject.id)
    } catch (err) {
      setWorkspaceMessage('')
      setWorkspaceError(
        err instanceof Error ? err.message : 'Video upload failed.',
      )
    } finally {
      setUploading(false)
    }
  }

  async function handleDeleteMedia(item: MediaUpload) {
    if (!activeProject) return

    if (!window.confirm(`Delete uploaded video "${item.filename}"?`)) {
      return
    }

    setDeletingMedia(item.id)
    setWorkspaceError('')

    try {
      await api.deleteUpload(activeProject.id, item.id)

      setMedia((current) =>
        current.filter((file) => file.id !== item.id),
      )

      if (selectedMediaId === item.id) {
        setVideoUrl(null)
        setSelectedMediaId(null)
      }

      setWorkspaceMessage('Uploaded video deleted.')
    } catch (err) {
      setWorkspaceError(
        err instanceof Error ? err.message : 'Could not delete video.',
      )
    } finally {
      setDeletingMedia(null)
    }
  }

  async function handleStartTranscription() {
    if (!activeProject || media.length === 0) return

    setStartingTranscription(true)
    setWorkspaceError('')
    setWorkspaceMessage('')

    try {
      const job = await api.createJob(activeProject.id, 'transcribe')
      setJobs((current) => [job, ...current])
      setWorkspaceMessage('Transcription job added to the processing queue.')

      await loadWorkspace(activeProject.id)
    } catch (err) {
      setWorkspaceError(
        err instanceof Error ? err.message : 'Could not start transcription.',
      )
    } finally {
      setStartingTranscription(false)
    }
  }

  async function handleStartTranslation() {
    if (!activeProject || transcript.length === 0) return

    setStartingTranslation(true)
    setWorkspaceError('')
    setWorkspaceMessage('')

    try {
      const job = await api.startTranslation(activeProject.id)
      setJobs((current) => [job, ...current])
      setWorkspaceMessage('Translation job added to the processing queue.')

      await loadWorkspace(activeProject.id)
    } catch (err) {
      setWorkspaceError(
        err instanceof Error ? err.message : 'Could not start translation.',
      )
    } finally {
      setStartingTranslation(false)
    }
  }

  async function handleSaveSpeakerVoice(speakerId: string) {
    if (!activeProject) return

    const voiceId = selectedSpeakerVoices[speakerId]
    const selectedVoice = voiceCatalog.find(
      (voice) => voice.id === voiceId && voice.available,
    )

    if (!selectedVoice) {
      setWorkspaceError('Please select an available Hindi voice.')
      return
    }

    setSavingSpeakerVoice(speakerId)
    setWorkspaceError('')
    setWorkspaceMessage('')

    try {
      const assignment = await api.assignVoice(activeProject.id, {
        speaker_id: speakerId,
        speaker_name: speakerId.replace('-', ' ').replace(/\\b\\w/g, (char) => char.toUpperCase()),
        provider: selectedVoice.provider,
        voice_id: selectedVoice.id,
        voice_name: selectedVoice.name,
        language: selectedVoice.language,
        speed: 0.90,
      })

      setVoices((current) => [
        ...current.filter((voice) => voice.speaker_id !== speakerId),
        assignment,
      ])
      setWorkspaceMessage(`Voice saved for ${speakerId}.`)
    } catch (err) {
      setWorkspaceError(
        err instanceof Error ? err.message : 'Could not save speaker voice.',
      )
    } finally {
      setSavingSpeakerVoice(null)
    }
  }

  async function handleStartVoiceGeneration() {
    if (
      !activeProject ||
      translations.length === 0 ||
      startingVoiceGeneration ||
      activeVoiceGenerationJob
    ) return

    const unassignedSpeakers = detectedSpeakers.filter(
      (speakerId) =>
        !voices.some(
          (voice) => voice.speaker_id === speakerId && voice.is_active,
        ),
    )

    if (unassignedSpeakers.length > 0) {
      setWorkspaceError(
        `Select and save a Hindi voice for: ${unassignedSpeakers.join(', ')}`,
      )
      return
    }

    setStartingVoiceGeneration(true)
    setWorkspaceError('')
    setWorkspaceMessage('')

    try {
      const job = await api.startVoiceGeneration(activeProject.id)
      setJobs((current) => [job, ...current])
      setWorkspaceMessage('Hindi voice generation job added to the processing queue.')
      await loadWorkspace(activeProject.id)
    } catch (err) {
      setWorkspaceError(
        err instanceof Error
          ? err.message
          : 'Could not start Hindi voice generation.',
      )
    } finally {
      setStartingVoiceGeneration(false)
    }
  }

  async function handleRegenerateVoiceSegment(segment: VoiceSegment) {
    if (!activeProject || regeneratingVoiceSegmentId || activeVoiceGenerationJob) return

    setRegeneratingVoiceSegmentId(segment.translation_segment_id)
    setWorkspaceError('')
    setWorkspaceMessage('')
    setPreviewUrl(null)
    setPreviews([])

    try {
      const job = await api.regenerateVoiceSegment(
        activeProject.id,
        segment.translation_segment_id,
      )
      setJobs((current) => [job, ...current])
      setWorkspaceMessage(
        `Voice regeneration queued for dialogue segment ${segment.segment_index + 1}.`,
      )
    } catch (err) {
      setWorkspaceError(
        err instanceof Error ? err.message : 'Could not regenerate voice segment.',
      )
      setRegeneratingVoiceSegmentId(null)
    }
  }

  async function handleStartRender() {
    if (!activeProject || !media.length || !voiceSegments.length ||
        startingRender || activeRenderJob) return

    setStartingRender(true)
    setWorkspaceError('')
    setWorkspaceMessage('')

    try {
      const job = await api.createJob(activeProject.id, 'render')
      setJobs((current) => [job, ...current])
      setWorkspaceMessage('Full-video preview rendering job added to the queue.')
    } catch (err) {
      setWorkspaceError(
        err instanceof Error ? err.message : 'Could not start video rendering.',
      )
    } finally {
      setStartingRender(false)
    }
  }

  async function handleDownloadExport(exportItem: VideoExport) {
    if (!activeProject || downloadingExport) return

    setDownloadingExport(exportItem.id)
    setWorkspaceError('')

    try {
      const blob = await api.getExportBlob(activeProject.id, exportItem.id)
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `voxdub-${exportItem.id}.mp4`
      document.body.appendChild(link)
      link.click()
      link.remove()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (err) {
      setWorkspaceError(
        err instanceof Error ? err.message : 'Could not download exported video.',
      )
    } finally {
      setDownloadingExport(null)
    }
  }

  async function refreshWorkspace() {
    if (activeProject) {
      await loadWorkspace(activeProject.id)
    }
  }

  const latestJob = jobs[0]

  const activeJob = jobs.find(
    (job) => job.status === 'queued' || job.status === 'running',
  )

  const activeTranscriptionJob = jobs.find(
    (job) =>
      job.job_type === 'transcribe' &&
      (job.status === 'queued' || job.status === 'running'),
  )

  const latestTranscriptionJob = jobs.find(
    (job) => job.job_type === 'transcribe',
  )

  const activeTranslationJob = jobs.find(
    (job) =>
      job.job_type === 'translate' &&
      (job.status === 'queued' || job.status === 'running'),
  )

  const activeRenderJob = jobs.find(
    (job) => job.job_type === 'render' &&
      (job.status === 'queued' || job.status === 'running'),
  )
  const latestRenderJob = jobs.find((job) => job.job_type === 'render')

  const activeVoiceGenerationJob = jobs.find(
    (job) =>
      job.job_type === 'generate_voice' &&
      (job.status === 'queued' || job.status === 'running'),
  )

  const hasActiveJobs = jobs.some(
    (job) => job.status === 'queued' || job.status === 'running',
  )
  const activeProjectId = activeProject?.id
  const activeTranscriptionJobId = activeTranscriptionJob?.id
  const activeTranslationJobId = activeTranslationJob?.id
  const activeVoiceGenerationJobId = activeVoiceGenerationJob?.id
  const activeRenderJobId = activeRenderJob?.id

  useEffect(() => {
    if (!activeProjectId || !hasActiveJobs) return

    let cancelled = false
    let polling = false
    let transcriptRefreshed = false
    let translationsRefreshed = false
    let voiceSegmentsRefreshed = false
    let previewsRefreshed = false

    const refreshJobs = async () => {
      if (polling) return
      polling = true

      try {
        const updatedJobs = await api.getJobs(activeProjectId)

        const completedTranscriptionJob = updatedJobs.some(
          (job) =>
            job.id === activeTranscriptionJobId &&
            job.job_type === 'transcribe' &&
            job.status === 'completed',
        )

        if (completedTranscriptionJob && !transcriptRefreshed) {
          transcriptRefreshed = true

          const updatedTranscript = await api.getTranscript(activeProjectId)

          if (!cancelled) setTranscript(updatedTranscript)
        }

        const completedTranslationJob = updatedJobs.some(
          (job) =>
            job.id === activeTranslationJobId &&
            job.job_type === 'translate' &&
            job.status === 'completed',
        )

        if (completedTranslationJob && !translationsRefreshed) {
          translationsRefreshed = true

          const updatedTranslations =
            await api.getTranslations(activeProjectId)

          if (!cancelled) setTranslations(updatedTranslations)
        }

        const completedVoiceJob = updatedJobs.some(
          (job) =>
            job.id === activeVoiceGenerationJobId &&
            job.job_type === 'generate_voice' &&
            job.status === 'completed',
        )

        if (completedVoiceJob && !voiceSegmentsRefreshed) {
          voiceSegmentsRefreshed = true

          const updatedSegments =
            await api.getVoiceSegments(activeProjectId)

          if (!cancelled) {
            setVoiceSegments(updatedSegments)
            setVoiceAudioRevision((current) => current + 1)
            setRegeneratingVoiceSegmentId(null)
            setWorkspaceMessage('Hindi voice generation completed. Updated audio is ready.')
          }
        }

        const failedVoiceJob = updatedJobs.find(
          (job) =>
            job.id === activeVoiceGenerationJobId &&
            job.job_type === 'generate_voice' &&
            (job.status === 'failed' || job.status === 'cancelled'),
        )

        if (failedVoiceJob && !cancelled) {
          setRegeneratingVoiceSegmentId(null)
          setWorkspaceError(
            failedVoiceJob.status === 'cancelled'
              ? 'Voice regeneration was cancelled.'
              : 'Voice regeneration failed. Please check the job details.',
          )
        }

        const completedRenderJob = updatedJobs.some(
          (job) => job.id === activeRenderJobId &&
            job.job_type === 'render' && job.status === 'completed',
        )

        if (completedRenderJob && !previewsRefreshed) {
          previewsRefreshed = true
          const updatedPreviews = await api.getPreviews(activeProjectId)
          if (!cancelled) setPreviews(updatedPreviews)
        }

        if (!cancelled) setJobs(updatedJobs)
      } catch {
        // Keep the last known data during temporary network errors.
      } finally {
        polling = false
      }
    }

    const intervalId = window.setInterval(() => {
      void refreshJobs()
    }, 2000)

    return () => {
      cancelled = true
      window.clearInterval(intervalId)
    }
  }, [
    activeProjectId,
    hasActiveJobs,
    activeTranscriptionJobId,
    activeTranslationJobId,
    activeVoiceGenerationJobId,
    activeRenderJobId,
  ])

  return (    <main className="app-shell">
      <aside className="sidebar">
        <a
          className="brand"
          href="/"
          aria-label="VOXDUB STUDIO home"
          onClick={(event) => {
            event.preventDefault()
            closeProject()
          }}
        >
          <span className="brand-icon">
            <AudioWaveform size={23} />
          </span>
          <span>VOXDUB <b>STUDIO</b></span>
        </a>

        <div className="sidebar-label">WORKSPACE</div>

        <button
          className={`nav-item ${activePage === 'home' ? 'active' : ''}`}
          type="button"
          onClick={() => {
            setActiveProject(null)
            setActivePage('home')
          }}
        >
          <Home size={18} /> Home
        </button>

        <button
          className={`nav-item ${!activeProject && activePage === 'projects' ? 'active' : ''}`}
          type="button"
          onClick={closeProject}
        >
          <Film size={18} /> Projects
        </button>

        {activeProject && (
          <button
            className={`nav-item ${activePage === 'projects' ? 'active' : ''}`}
            type="button"
            onClick={() => setActivePage('projects')}
          >
            <Video size={18} /> Current project
          </button>
        )}

        <button
          className={`nav-item ${activePage === 'voices' ? 'active' : ''}`}
          type="button"
          onClick={() => setActivePage('voices')}
        >
          <Mic size={18} /> All Voices
        </button>

        <button
          className={`nav-item ${activePage === 'settings' ? 'active' : ''}`}
          type="button"
          onClick={() => setActivePage('settings')}
        >
          <SettingsIcon size={18} /> Settings & Profile
        </button>

        <div className="sidebar-bottom">
          <div className="sidebar-note">
            <Sparkles size={17} />
            <div>
              <strong>Your dubbing studio</strong>
              <span>Create multilingual videos with AI.</span>
            </div>
          </div>
          <span className="version-label">VOXDUB STUDIO · LOCAL</span>
        </div>
      </aside>

      <section className="main-area">
        <header className="topbar">
          <div className="mobile-brand">
            <span className="brand-icon">
              <AudioWaveform size={21} />
            </span>
            <span>VOXDUB <b>STUDIO</b></span>
          </div>
          <div className="topbar-spacer" />
          <span className="local-status">
            <span /> Local workspace
          </span>
        </header>

        <nav className="mobile-bottom-nav" aria-label="Main navigation">
          <button
            type="button"
            className={activePage === 'home' ? 'active' : ''}
            onClick={() => {
              setActiveProject(null)
              setActivePage('home')
            }}
          >
            <Home size={20} />
            <span>Home</span>
          </button>

          <button
            type="button"
            className={!activeProject && activePage === 'projects' ? 'active' : ''}
            onClick={closeProject}
          >
            <Film size={20} />
            <span>Projects</span>
          </button>

          {activeProject && (
            <button
              type="button"
              className={activePage === 'projects' ? 'active' : ''}
              onClick={() => setActivePage('projects')}
            >
              <Video size={20} />
              <span>Current</span>
            </button>
          )}

          <button
            type="button"
            className={activePage === 'voices' ? 'active' : ''}
            onClick={() => setActivePage('voices')}
          >
            <Mic size={20} />
            <span>Voices</span>
          </button>

          <button
            type="button"
            className={activePage === 'settings' ? 'active' : ''}
            onClick={() => setActivePage('settings')}
          >
            <SettingsIcon size={20} />
            <span>Settings</span>
          </button>
        </nav>

        {activePage === 'settings' ? (
          <div className="content settings-content">
            <section className="settings-heading">
              <div className="eyebrow">YOUR STUDIO</div>
              <h1>Settings & Profile</h1>
              <p>Manage your local VOXDUB STUDIO workspace.</p>
            </section>
            <section className="profile-card">
              <div className="profile-avatar"><AudioWaveform size={30} /></div>
              <div className="profile-details">
                <div className="eyebrow">LOCAL PROFILE</div>
                <h2>VOXDUB Creator</h2>
                <p>Personal workspace · This device</p>
              </div>
              <span className="profile-status">Local</span>
            </section>
            <section className="settings-section">
              <div className="section-heading">
                <div><div className="eyebrow">PREFERENCES</div><h2>Studio settings</h2></div>
                <SettingsIcon size={20} />
              </div>
              <div className="settings-list">
                <article className="settings-item">
                  <span className="settings-item-icon"><Languages size={19} /></span>
                  <div><strong>Dubbing language</strong><p>Hindi is the current default target language for new projects.</p></div>
                </article>
                <article className="settings-item">
                  <span className="settings-item-icon"><Mic size={19} /></span>
                  <div><strong>Voice library</strong><p>Browse and audition available Piper and Supertonic voices.</p></div>
                  <button className="subtle-button" onClick={() => setActivePage('voices')}>Open voices</button>
                </article>
                <article className="settings-item">
                  <span className="settings-item-icon"><Film size={19} /></span>
                  <div><strong>Projects & media</strong><p>Your projects and uploaded media are managed in this local workspace.</p></div>
                  <button className="subtle-button" onClick={closeProject}>View projects</button>
                </article>
                <article className="settings-item">
                  <span className="settings-item-icon"><ShieldCheck size={19} /></span>
                  <div><strong>Privacy</strong><p>Workspace API is configured for local access on this device.</p></div>
                </article>
              </div>
            </section>
            <footer className="footer"><span>VOXDUB STUDIO</span><span>Local workspace settings</span></footer>
          </div>
        ) : activePage === 'voices' ? (
          <VoiceLibrary />
        ) : activeProject ? (
          <div className="content workspace-content">
            <div className="workspace-header">
              <button className="back-button" onClick={closeProject}>
                <ArrowLeft size={17} /> All projects
              </button>

              <div className="workspace-title-row">
                <div>
                  <div className="eyebrow">PROJECT WORKSPACE</div>
                  <h1>{activeProject.name}</h1>
                  <p>
                    {languageName(activeProject.source_language)}
                    <span className="language-arrow"> → </span>
                    {languageName(activeProject.target_language)}
                  </p>
                </div>

                <span className={`status status-${activeProject.status}`}>
                  {activeProject.status}
                </span>
              </div>

              {activeProject.description && (
                <p className="workspace-description">
                  {activeProject.description}
                </p>
              )}
            </div>

            {workspaceError && (
              <div className="error-message" role="alert">
                <span>{workspaceError}</span>
                <button
                  onClick={() => setWorkspaceError('')}
                  aria-label="Dismiss error"
                >
                  <X size={16} />
                </button>
              </div>
            )}

            {workspaceMessage && (
              <div className="success-message" role="status">
                <CheckCircle2 size={16} />
                <span>{workspaceMessage}</span>
                <button
                  onClick={() => setWorkspaceMessage('')}
                  aria-label="Dismiss message"
                >
                  <X size={15} />
                </button>
              </div>
            )}

            {workspaceLoading ? (
              <div className="empty-state">
                <RefreshCw size={25} className="spinning" />
                <strong>Loading project…</strong>
                <span>
                  Getting your videos, transcript and processing jobs.
                </span>
              </div>
            ) : (
              <>
                <section className="workspace-panel">
                  <div className="section-heading">
                    <div>
                      <div className="eyebrow">STEP 01</div>
                      <h2>Your video</h2>
                    </div>

                    <button
                      className="refresh-button"
                      onClick={() => void refreshWorkspace()}
                      disabled={workspaceLoading}
                      aria-label="Refresh workspace"
                    >
                      <RefreshCw size={17} />
                    </button>
                  </div>

                  <div className="upload-area">
                    <span className="upload-icon">
                      <Upload size={25} />
                    </span>

                    <h3>
                      {uploading
                        ? 'Uploading your video…'
                        : 'Upload a video to begin'}
                    </h3>

                    <p>MP4, MOV, or MKV · Maximum file size 500 MB</p>

                    <label
                      className={`primary-button upload-button ${
                        uploading ? 'disabled' : ''
                      }`}
                    >
                      {uploading ? (
                        <>
                          <RefreshCw size={16} className="spinning" />
                          Uploading…
                        </>
                      ) : (
                        <>
                          <Upload size={17} />
                          Choose video
                        </>
                      )}

                      <input
                        type="file"
                        accept=".mp4,.mov,.mkv,video/mp4,video/quicktime,video/x-matroska"
                        onChange={(event) => void handleUpload(event)}
                        disabled={uploading}
                        hidden
                      />
                    </label>

                    <small>
                      The server checks that the uploaded file contains a
                      valid video stream.
                    </small>
                  </div>

                  {media.length > 0 && (
                    <div className="media-list">
                      <h3>Uploaded videos ({media.length})</h3>

                      {media.map((item) => (
                        <div className="media-item" key={item.id}>
                          <span className="media-icon">
                            <FileVideo size={21} />
                          </span>

                          <div className="media-info">
                            <strong>{item.filename}</strong>
                            <span>
                              {formatBytes(item.size_bytes)} ·{' '}
                              {formatDate(item.created_at)}
                            </span>
                          </div>

                          <button
                            type="button"
                            className="subtle-button"
                            onClick={() => void handleSelectVideo(item)}
                            disabled={videoLoading}
                          >
                            <Play size={15} />
                            Preview
                          </button>

                          <button
                            type="button"
                            className="delete-button"
                            onClick={() => void handleDeleteMedia(item)}
                            disabled={deletingMedia === item.id}
                            aria-label={`Delete ${item.filename}`}
                            title="Delete video"
                          >
                            {deletingMedia === item.id ? (
                              <RefreshCw
                                size={15}
                                className="spinning"
                              />
                            ) : (
                              <Trash2 size={15} />
                            )}
                          </button>
                        </div>
                      ))}
                    </div>
                  )}

                  {videoLoading && (
                    <div className="workspace-empty video-loading">
                      <RefreshCw size={18} className="spinning" />
                      <span>Loading video preview…</span>
                    </div>
                  )}

                  {videoUrl && (
                    <div className="video-preview">
                      <div className="section-heading">
                        <div>
                          <div className="eyebrow">VIDEO PLAYER</div>
                          <h3>
                            {selectedMedia?.filename ?? 'Video preview'}
                          </h3>
                        </div>

                        <span className="step-icon">
                          <Video size={19} />
                        </span>
                      </div>

                      <video
                        key={selectedMediaId}
                        src={videoUrl}
                        controls
                        playsInline
                        preload="metadata"
                      />
                    </div>
                  )}
                </section>

                <section className="workspace-panel">
                  <div className="section-heading">
                    <div>
                      <div className="eyebrow">STEP 02</div>
                      <h2>Transcription</h2>
                    </div>

                    <span className="step-icon">
                      <Mic size={19} />
                    </span>
                  </div>

                  <p className="panel-description">
                    Convert the speech in your uploaded video into
                    timestamped text.
                  </p>

                  <div className="transcription-action">
                    <div>
                      <strong>Speech recognition</strong>
                      <span>
                        Source language:{' '}
                        {languageName(activeProject.source_language)}
                      </span>
                    </div>

                    <button
                      className="primary-button"
                      onClick={() => void handleStartTranscription()}
                      disabled={
                        media.length === 0 ||
                        startingTranscription ||
                        Boolean(activeJob)
                      }
                    >
                      {startingTranscription ? (
                        <>
                          <RefreshCw size={16} className="spinning" />
                          Starting…
                        </>
                      ) : (
                        <>
                          <Play size={16} />
                          Start transcription
                        </>
                      )}
                    </button>
                  </div>

                  {media.length === 0 && (
                    <p className="hint-text">
                      Upload a video before starting transcription.
                    </p>
                  )}

                  {activeTranscriptionJob?.status === 'queued' && (
                    <div className="hint-text">
                      Transcription is queued. Waiting for a worker.
                    </div>
                  )}

                  {activeTranscriptionJob?.status === 'running' && (
                    <div className="transcription-status">
                      <div className="transcription-status-heading">
                        <RefreshCw size={15} className="spinning" />
                        <strong>
                          Transcription is running —{' '}
                          {activeTranscriptionJob.progress}%
                        </strong>
                      </div>
                      <div
                        className="progress-track"
                        role="progressbar"
                        aria-label="Transcription progress"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={activeTranscriptionJob.progress}
                      >
                        <div
                          className="progress-fill"
                          style={{
                            width: `${Math.min(100, Math.max(0, activeTranscriptionJob.progress))}%`,
                          }}
                        />
                      </div>
                      <p className="hint-text">
                        Progress updates when transcription stages finish.
                      </p>
                    </div>
                  )}

                  {latestTranscriptionJob?.status === 'failed' && (
                    <div className="error-message">
                      <strong>Transcription failed.</strong>
                      {latestTranscriptionJob.error_message && (
                        <p>{latestTranscriptionJob.error_message}</p>
                      )}
                    </div>
                  )}

                  {latestTranscriptionJob?.status === 'completed' && (
                    <div className="success-message">
                      <CheckCircle2 size={16} />
                      <span>
                        Transcription completed. {transcript.length}{' '}
                        transcript segments loaded.
                      </span>
                    </div>
                  )}

                  {!latestTranscriptionJob && transcript.length > 0 && (
                    <div className="success-message">
                      <CheckCircle2 size={16} />
                      <span>
                        Transcript loaded: {transcript.length} segments.
                      </span>
                    </div>
                  )}

                  {transcript.length > 0 && (
                    <div className="transcript-list">
                      <h3>Transcript preview</h3>

                      {transcript.slice(0, 5).map((segment) => (
                        <div
                          className="transcript-item"
                          key={segment.id}
                        >
                          <div className="transcript-meta">
                            <span>#{segment.segment_index + 1}</span>
                            <span>
                              {segment.start_time.toFixed(2)}s –{' '}
                              {segment.end_time.toFixed(2)}s
                            </span>
                            <span>
                              {segment.speaker_id ?? 'Speaker unknown'}
                            </span>
                          </div>

                          <p>{segment.text}</p>
                        </div>
                      ))}

                      {transcript.length > 5 && (
                        <p className="hint-text">
                          Showing 5 of {transcript.length} segments. Full
                          speaker review will follow.
                        </p>
                      )}
                    </div>
                  )}
                </section>                <section className="workspace-panel">
                  <div className="section-heading">
                    <div>
                      <div className="eyebrow">STEP 03</div>
                      <h2>Processing jobs</h2>
                    </div>

                    <button
                      className="refresh-button"
                      onClick={() => void refreshWorkspace()}
                      aria-label="Refresh processing jobs"
                    >
                      <RefreshCw size={17} />
                    </button>
                  </div>

                  {jobs.length === 0 ? (
                    <div className="empty-state compact-empty">
                      <Clock3 size={23} />
                      <strong>No processing jobs yet</strong>
                      <span>
                        Your transcription jobs will appear here.
                      </span>
                    </div>
                  ) : (
                    <div className="job-list">
                      {jobs.map((job) => (
                        <div className="job-item" key={job.id}>
                          <span className="job-icon">
                            {job.status === 'completed' ? (
                              <CheckCircle2 size={19} />
                            ) : job.status === 'failed' ? (
                              <AlertCircle size={19} />
                            ) : (
                              <RefreshCw
                                size={19}
                                className={
                                  job.status === 'running' ? 'spinning' : ''
                                }
                              />
                            )}
                          </span>

                          <div className="job-info">
                            <strong>
                              {job.job_type.replaceAll('_', ' ')}
                            </strong>

                            <span>
                              {job.status} · {job.progress}% ·{' '}
                              {formatDate(job.created_at)}
                            </span>

                            {job.error_message && (
                              <span className="job-error">
                                {job.error_message}
                              </span>
                            )}

                            <div className="progress-track">
                              <div
                                className="progress-fill"
                                style={{
                                  width: `${Math.min(
                                    100,
                                    Math.max(0, job.progress),
                                  )}%`,
                                }}
                              />
                            </div>
                          </div>

                          <span
                            className={`status status-${job.status}`}
                          >
                            {job.status}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {latestJob && (
                    <p className="hint-text">
                      Last updated: {formatDate(latestJob.updated_at)}.
                      Progress updates automatically while jobs are running.
                    </p>
                  )}
                </section>

                <section className="workspace-panel">
                  <div className="section-heading">
                    <div>
                      <div className="eyebrow">STEP 04</div>
                      <h2>Hindi translation</h2>
                    </div>

                    <Languages size={21} />
                  </div>

                  <p className="panel-description">
                    Translate your transcript into Hindi using the configured
                    offline translation provider.
                  </p>

                  <div className="transcription-actions">
                    <div className="language-summary">
                      <span>
                        Source: {languageName(activeProject.source_language)}
                      </span>
                      <span>Target: Hindi</span>
                    </div>

                    <button
                      className="primary-button"
                      onClick={() => void handleStartTranslation()}
                      disabled={
                        transcript.length === 0 ||
                        startingTranslation ||
                        Boolean(activeTranslationJob)
                      }
                    >
                      {startingTranslation ? (
                        <>
                          <RefreshCw size={16} className="spinning" />
                          Starting…
                        </>
                      ) : translations.length > 0 ? (
                        <>
                          <Languages size={16} />
                          Re-translate to Hindi
                        </>
                      ) : (
                        <>
                          <Languages size={16} />
                          Start Hindi translation
                        </>
                      )}
                    </button>
                  </div>

                  {transcript.length === 0 && (
                    <p className="hint-text">
                      Complete transcription before starting translation.
                    </p>
                  )}

                  {translations.length > 0 && (
                    <div className="transcript-list">
                      <h3>
                        Hindi translation ({translations.length} segments)
                      </h3>

                      {translations.map((segment) => (
                        <div className="transcript-item" key={segment.id}>
                          <div className="transcript-meta">
                            <span>#{segment.segment_index + 1}</span>
                            <span>
                              {segment.start_time.toFixed(2)}s –{' '}
                              {segment.end_time.toFixed(2)}s
                            </span>
                          </div>

                          <p>{segment.source_text}</p>
                          <p>{segment.translated_text}</p>
                        </div>
                      ))}
                    </div>
                  )}

                  {detectedSpeakers.length > 0 && (
                    <div className="transcript-list">
                      <h3>Speaker voice assignments</h3>
                      {detectedSpeakers.map((speakerId) => {
                        const assignment = voices.find(
                          (voice) =>
                            voice.speaker_id === speakerId && voice.is_active,
                        )
                        const selection = selectedSpeakerVoices[speakerId] ?? ''
                        const needsManualSelection = !assignment

                        return (
                          <div className="transcript-item" key={speakerId}>
                            <div className="transcript-meta">
                              <strong>{speakerId}</strong>
                              <span>
                                {assignment
                                  ? `Assigned: ${assignment.voice_name}`
                                  : 'Voice selection required'}
                              </span>
                            </div>

                            {needsManualSelection && (
                              <>
                                <label>
                                  Select Hindi voice
                                  <select
                                    value={selection}
                                    onChange={(event) =>
                                      setSelectedSpeakerVoices((current) => ({
                                        ...current,
                                        [speakerId]: event.target.value,
                                      }))
                                    }
                                  >
                                    <option value="">Choose a voice…</option>
                                    {voiceCatalog
                                      .filter(
                                        (voice) =>
                                          voice.available &&
                                          voice.language === 'hi-IN',
                                      )
                                      .map((voice) => (
                                        <option key={voice.id} value={voice.id}>
                                          {voice.name} · {voice.voice_type} · {voice.provider}
                                        </option>
                                      ))}
                                  </select>
                                </label>
                                <button
                                  type="button"
                                  className="primary-button"
                                  onClick={() =>
                                    void handleSaveSpeakerVoice(speakerId)
                                  }
                                  disabled={
                                    !selection ||
                                    savingSpeakerVoice === speakerId
                                  }
                                >
                                  {savingSpeakerVoice === speakerId
                                    ? 'Saving…'
                                    : 'Save voice'}
                                </button>
                              </>
                            )}
                          </div>
                        )
                      })}
                    </div>
                  )}

                  {voices.length > 0 && (
                    <div className="success-message">
                      <Mic size={16} />
                      <span>
                        {voices.length} voice assignment(s) available.
                      </span>
                    </div>
                  )}

                  <div className="transcription-actions">
                    <button
                      className="primary-button"
                      onClick={() => void handleStartVoiceGeneration()}
                      disabled={
                        translations.length === 0 ||
                        startingVoiceGeneration ||
                        Boolean(activeVoiceGenerationJob) ||
                        detectedSpeakers.some(
                          (speakerId) =>
                            !voices.some(
                              (voice) =>
                                voice.speaker_id === speakerId && voice.is_active,
                            ),
                        )
                      }
                    >
                      {startingVoiceGeneration ? (
                        <>
                          <RefreshCw size={16} className="spinning" />
                          Starting voice generation…
                        </>
                      ) : activeVoiceGenerationJob ? (
                        <>
                          <RefreshCw size={16} className="spinning" />
                          Voice generation queued…
                        </>
                      ) : (
                        <>
                          <Mic size={16} />
                          Generate Hindi voices
                        </>
                      )}
                    </button>
                  </div>

                  {voiceSegments.length > 0 && (
                    <div className="transcript-list">
                      <h3>
                        Generated voice ({voiceSegments.length} segments)
                      </h3>

                      {voiceSegments.map((segment) => (
                        <div className="transcript-item" key={segment.id}>
                          <div className="transcript-meta">
                            <span>#{segment.segment_index + 1}</span>
                            <span>
                              {segment.start_time.toFixed(2)}s –{' '}
                              {segment.end_time.toFixed(2)}s
                            </span>
                          </div>
                          <p>
                            Speaker: {segment.speaker_id} · {segment.voice_id}
                          </p>
                          <p>
                            {segment.audio_available
                              ? 'Audio generated'
                              : 'Audio unavailable'}
                          </p>
                          <VoiceSegmentPlayer
                            key={`${segment.id}:${voiceAudioRevision}`}
                            projectId={activeProject.id}
                            segment={segment}
                          />
                          <button
                            type="button"
                            className="secondary-button"
                            onClick={() => void handleRegenerateVoiceSegment(segment)}
                            disabled={
                              Boolean(regeneratingVoiceSegmentId) ||
                              Boolean(activeVoiceGenerationJob)
                            }
                          >
                            {regeneratingVoiceSegmentId === segment.translation_segment_id
                              ? 'Regenerating voice…'
                              : 'Regenerate voice'}
                          </button>
                        </div>
                      ))}
                    </div>
                  )}

                  {translations.length === 0 && transcript.length > 0 && (
                    <p className="hint-text">
                      No Hindi translations loaded yet. Start a translation
                      job, then refresh to check its result.
                    </p>
                  )}
                </section>

                <section className="workspace-panel">
                  <div className="section-heading">
                    <div>
                      <div className="eyebrow">STEP 05</div>
                      <h2>Preview and final export</h2>
                    </div>
                    <span className="step-icon">
                      <Film size={20} />
                    </span>
                  </div>

                  <p className="panel-description">
                    Combine the Hindi voice segments with separated background
                    music and sound effects, then export your synchronized MP4.
                  </p>

                  <div className="transcription-actions">
                    <div>
                      <strong>Render dubbed video</strong>
                      <span>
                        {voiceSegments.length} generated voice segments ready
                      </span>
                    </div>

                    <button
                      className="primary-button"
                      onClick={() => void handleStartRender()}
                      disabled={
                        media.length === 0 ||
                        voiceSegments.length === 0 ||
                        startingRender ||
                        Boolean(activeRenderJob)
                      }
                    >
                      {startingRender || activeRenderJob ? (
                        <>
                          <RefreshCw size={16} className="spinning" />
                          {activeRenderJob?.status === 'running'
                            ? 'Rendering…'
                            : 'Queued…'}
                        </>
                      ) : (
                        <>
                          <Film size={16} />
                          Generate full-video preview
                        </>
                      )}
                    </button>
                  </div>

                  {voiceSegments.length === 0 && (
                    <p className="hint-text">
                      Generate Hindi voices before rendering the final video.
                    </p>
                  )}

                  {activeRenderJob && (
                    <div className="transcription-status">
                      <div className="transcription-status-heading">
                        <RefreshCw size={15} className="spinning" />
                        <strong>
                          Video rendering {activeRenderJob.status} —{' '}
                          {activeRenderJob.progress}%
                        </strong>
                      </div>
                      <div
                        className="progress-track"
                        role="progressbar"
                        aria-label="Video rendering progress"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={activeRenderJob.progress}
                      >
                        <div
                          className="progress-fill"
                          style={{
                            width: `${Math.min(100, Math.max(0, activeRenderJob.progress))}%`,
                          }}
                        />
                      </div>
                      <p className="hint-text">
                        Rendering uses audio separation and FFmpeg. Processing
                        time depends on video length.
                      </p>
                    </div>
                  )}

                  {latestRenderJob?.status === 'failed' && (
                    <div className="error-message">
                      <strong>Video rendering failed.</strong>
                      {latestRenderJob.error_message && (
                        <p>{latestRenderJob.error_message}</p>
                      )}
                    </div>
                  )}

                  {latestRenderJob?.status === 'completed' && (
                    <div className="success-message">
                      <CheckCircle2 size={16} />
                      <span>Dubbed preview is ready for review.</span>
                    </div>
                  )}

                  <div className="transcript-list">
                    <h3>Dubbed video previews ({previews.length})</h3>

                    {previews.length === 0 ? (
                      <p className="hint-text">
                        Your complete dubbed video preview will appear here after rendering.
                      </p>
                    ) : (
                      previews.map((preview) => (
                        <div className="media-item" key={preview.id}>
                          <div className="media-info">
                            <strong>Dubbed preview · {preview.status}</strong>
                            <span>
                              {formatBytes(preview.file_size)} ·{' '}
                              {preview.duration.toFixed(1)}s ·{' '}
                              {preview.voice_segment_count} voice segments
                            </span>
                            <span>{formatDate(preview.created_at)}</span>
                          </div>
                          <button
                            type="button"
                            className="primary-button"
                            onClick={() => void handleLoadPreview(preview)}
                            disabled={loadingPreview}
                          >
                            {loadingPreview ? 'Loading…' : 'Play full preview'}
                          </button>
                          {preview.status === 'ready' && (
                            <button
                              type="button"
                              className="primary-button"
                              onClick={() => void handleApprovePreview(preview)}
                              disabled={approvingPreview || reviewedPreviewId !== preview.id}
                            >
                              {approvingPreview ? 'Approving…' : 'Approve & export MP4'}
                            </button>
                          )}
                        </div>
                      ))
                    )}

                    {previewUrl && (
                      <div className="video-preview">
                        <h3>Full dubbed video preview</h3>
                        <video
                          controls
                          playsInline
                          preload="metadata"
                          src={previewUrl}
                          onSeeking={(event) => {
                            previewWatchRef.current.lastTime = event.currentTarget.currentTime
                          }}
                          onTimeUpdate={(event) => {
                            const current = event.currentTarget.currentTime
                            const watch = previewWatchRef.current
                            const delta = current - watch.lastTime
                            if (delta > 0 && delta <= 1.5) watch.watched += delta
                            watch.lastTime = current
                          }}
                          onEnded={(event) => {
                            const watch = previewWatchRef.current
                            const duration = event.currentTarget.duration
                            if (loadedPreviewId && watch.previewId === loadedPreviewId && Number.isFinite(duration) && watch.watched >= duration * 0.97) {
                              setReviewedPreviewId(loadedPreviewId)
                            } else {
                              setWorkspaceError('Please play the complete preview without skipping before export approval.')
                            }
                          }}
                          style={{ width: '100%', maxHeight: '65vh', borderRadius: '12px' }}
                        >
                          Your browser does not support video playback.
                        </video>
                        <p className="hint-text">
                          Review the complete video and audio synchronization before approving the final export.
                        </p>
                      </div>
                    )}
                  </div>

                  <div className="transcript-list">
                    <h3>Approved MP4 exports ({exports.length})</h3>

                    {exports.length === 0 ? (
                      <p className="hint-text">
                        Your completed MP4 exports will appear here.
                      </p>
                    ) : (
                      exports.map((item) => (
                        <div className="media-item" key={item.id}>
                          <span className="media-icon">
                            <Film size={20} />
                          </span>
                          <div className="media-info">
                            <strong>VOXDUB {item.file_type.toUpperCase()}</strong>
                            <span>
                              {formatBytes(item.file_size)} ·{' '}
                              {formatDate(item.created_at)}
                            </span>
                          </div>
                          <button
                            type="button"
                            className="subtle-button"
                            onClick={() => void handleDownloadExport(item)}
                            disabled={
                              downloadingExport !== null ||
                              item.status !== 'completed'
                            }
                          >
                            {downloadingExport === item.id ? (
                              <RefreshCw size={15} className="spinning" />
                            ) : (
                              <Upload size={15} />
                            )}
                            Download
                          </button>
                        </div>
                      ))
                    )}
                  </div>
                </section>
              </>
            )}

            <footer className="footer">
              <span>VOXDUB STUDIO</span>
              <span>Project workspace</span>
            </footer>
          </div>
        ) : activePage === 'home' ? (
          <div className="content dashboard-content">
            <section className="dashboard-hero">
              <div className="eyebrow"><Sparkles size={14} /> YOUR AI DUBBING STUDIO</div>
              <h1>Welcome to your<br /><span>creative studio.</span></h1>
              <p>Turn your videos into multilingual experiences with AI-powered dubbing.</p>
              <button className="primary-button" onClick={() => setShowCreate(true)}>
                <Plus size={18} /> Create new project
              </button>
            </section>

            <section className="dashboard-stats">
              <article className="dashboard-stat">
                <span className="dashboard-stat-icon purple"><Film size={20} /></span>
                <div><strong>{projects.length}</strong><span>Total projects</span></div>
              </article>
              <article className="dashboard-stat">
                <span className="dashboard-stat-icon blue"><RefreshCw size={20} /></span>
                <div><strong>{projects.filter((project) => project.status === 'processing').length}</strong><span>Processing</span></div>
              </article>
              <article className="dashboard-stat">
                <span className="dashboard-stat-icon pink"><CheckCircle2 size={20} /></span>
                <div><strong>{projects.filter((project) => project.status === 'completed').length}</strong><span>Completed</span></div>
              </article>
            </section>

            <section className="dashboard-quick">
              <div className="section-heading"><div><div className="eyebrow">GET STARTED</div><h2>Quick actions</h2></div></div>
              <div className="dashboard-action-grid">
                <button className="dashboard-action" onClick={() => setShowCreate(true)}>
                  <span className="dashboard-action-icon purple"><Video size={22} /></span>
                  <strong>New video project</strong><small>Upload and dub a video</small>
                </button>
                <button className="dashboard-action" onClick={() => setActivePage('voices')}>
                  <span className="dashboard-action-icon pink"><Mic size={22} /></span>
                  <strong>Explore voices</strong><small>Audition AI voices</small>
                </button>
                <button className="dashboard-action" onClick={() => setActivePage('settings')}>
                  <span className="dashboard-action-icon blue"><SettingsIcon size={22} /></span>
                  <strong>Studio settings</strong><small>Profile and preferences</small>
                </button>
              </div>
            </section>

            <section className="projects-section dashboard-recent">
              <div className="section-heading">
                <div><div className="eyebrow">PICK UP WHERE YOU LEFT OFF</div><h2>Recent projects</h2></div>
                <button className="subtle-button" onClick={closeProject}>View all projects <ArrowLeft size={15} /></button>
              </div>
              {loading ? (
                <div className="empty-state"><RefreshCw size={24} className="spinning" /><strong>Loading projects…</strong></div>
              ) : projects.length === 0 ? (
                <div className="empty-state"><div className="empty-icon"><Film size={26} /></div><strong>Your studio is ready</strong><span>Create your first project to begin dubbing.</span><button className="secondary-button" onClick={() => setShowCreate(true)}><Plus size={16} /> Create project</button></div>
              ) : (
                <div className="project-grid">
                  {projects.slice(0, 3).map((project) => (
                    <button className="project-card project-card-clickable dashboard-project-card" key={project.id} onClick={() => void openProject(project)}>
                      <div className="project-card-top"><div className="project-icon"><Film size={21} /></div><span className={`status status-${project.status}`}>{project.status}</span></div>
                      <h3>{project.name}</h3>
                      <div className="project-languages"><span>{languageName(project.source_language)}</span><span className="language-arrow">→</span><span>{languageName(project.target_language)}</span></div>
                      <span className="open-project-hint">Open project →</span>
                    </button>
                  ))}
                </div>
              )}
            </section>
            <footer className="footer"><span>VOXDUB STUDIO</span><span>Your multilingual video studio.</span></footer>
          </div>
        ) : (
          <div className="content">
            <section className="welcome">
              <div className="eyebrow">
                <Sparkles size={14} /> AI VIDEO DUBBING WORKSPACE
              </div>

              <h1>
                Give your videos
                <br />
                <span>a new voice.</span>
              </h1>

              <p>
                Translate, dub, and create multilingual videos in your
                own studio.
              </p>

              <button
                className="primary-button"
                onClick={() => setShowCreate(true)}
              >
                <Plus size={18} /> New project
              </button>
            </section>

            <section className="feature-strip">
              <div className="feature-item">
                <span className="feature-icon purple">
                  <Video size={19} />
                </span>
                <div>
                  <strong>Video dubbing</strong>
                  <small>Start with your video</small>
                </div>
              </div>

              <div className="feature-item">
                <span className="feature-icon blue">
                  <Languages size={19} />
                </span>
                <div>
                  <strong>Multiple languages</strong>
                  <small>Reach more viewers</small>
                </div>
              </div>

              <div className="feature-item">
                <span className="feature-icon pink">
                  <AudioWaveform size={19} />
                </span>
                <div>
                  <strong>AI voice generation</strong>
                  <small>Choose your voice style</small>
                </div>
              </div>
            </section>

            <section className="projects-section">
              <div className="section-heading">
                <div>
                  <div className="eyebrow">YOUR WORKSPACE</div>
                  <h2>Recent projects</h2>
                </div>

                <button
                  className="refresh-button"
                  onClick={() => void loadProjects()}
                  disabled={loading}
                  aria-label="Refresh projects"
                >
                  <RefreshCw
                    size={17}
                    className={loading ? 'spinning' : ''}
                  />
                </button>
              </div>

              {error && (
                <div className="error-message" role="alert">
                  <span>{error}</span>
                  <button
                    onClick={() => setError('')}
                    aria-label="Dismiss error"
                  >
                    <X size={16} />
                  </button>
                </div>
              )}

              {loading ? (
                <div className="empty-state">
                  <RefreshCw size={25} className="spinning" />
                  <strong>Loading your projects…</strong>
                  <span>Connecting to your local workspace.</span>
                </div>
              ) : projects.length === 0 ? (
                <div className="empty-state">
                  <div className="empty-icon">
                    <Film size={27} />
                  </div>

                  <strong>No projects yet</strong>
                  <span>
                    Create your first project to start dubbing a video.
                  </span>

                  <button
                    className="secondary-button"
                    onClick={() => setShowCreate(true)}
                  >
                    <Plus size={16} /> Create your first project
                  </button>
                </div>
              ) : (
                <div className="project-grid">
                  {projects.map((project) => (
                    <article
                      className="project-card project-card-clickable"
                      key={project.id}
                      role="button"
                      tabIndex={0}
                      onClick={() => void openProject(project)}
                      onKeyDown={(event) => {
                        if (
                          event.key === 'Enter' ||
                          event.key === ' '
                        ) {
                          event.preventDefault()
                          void openProject(project)
                        }
                      }}
                      aria-label={`Open project ${project.name}`}
                    >
                      <div className="project-card-top">
                        <div className="project-icon">
                          <Film size={21} />
                        </div>

                        <span
                          className={`status status-${project.status}`}
                        >
                          {project.status}
                        </span>
                      </div>

                      <h3>{project.name}</h3>

                      {project.description && (
                        <p className="project-description">
                          {project.description}
                        </p>
                      )}

                      <div className="project-languages">
                        <span>
                          {languageName(project.source_language)}
                        </span>
                        <span className="language-arrow">→</span>
                        <span>
                          {languageName(project.target_language)}
                        </span>
                      </div>

                      <div className="project-card-footer">
                        <span>
                          <Clock3 size={13} />{' '}
                          {new Date(
                            project.updated_at,
                          ).toLocaleDateString()}
                        </span>

                        <button
                          className="delete-button"
                          onClick={(event) => {
                            event.stopPropagation()
                            void handleDelete(project)
                          }}
                          disabled={deleting === project.id}
                          aria-label={`Delete ${project.name}`}
                          title="Delete project"
                        >
                          {deleting === project.id ? (
                            <RefreshCw
                              size={15}
                              className="spinning"
                            />
                          ) : (
                            <Trash2 size={15} />
                          )}
                        </button>
                      </div>

                      <span className="open-project-hint">
                        Open project →
                      </span>
                    </article>
                  ))}
                </div>
              )}
            </section>            <footer className="footer">
              <span>VOXDUB STUDIO</span>
              <span>Built for multilingual storytelling.</span>
            </footer>
          </div>
        )}

      </section>

      {showCreate && (
        <div
          className="modal-backdrop"
          onMouseDown={(event) => {
            if (
              event.target === event.currentTarget &&
              !creating
            ) {
              setShowCreate(false)
            }
          }}
        >
          <section
            className="modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="create-title"
          >
            <div className="modal-heading">
              <div>
                <div className="eyebrow">NEW WORKSPACE</div>
                <h2 id="create-title">Create a project</h2>
              </div>

              <button
                className="close-button"
                onClick={() => setShowCreate(false)}
                disabled={creating}
                aria-label="Close"
              >
                <X size={20} />
              </button>
            </div>

            <form onSubmit={handleCreate}>
              <label htmlFor="project-name">Project name</label>

              <input
                id="project-name"
                value={projectName}
                onChange={(event) =>
                  setProjectName(event.target.value)
                }
                placeholder="My first dubbed video"
                maxLength={200}
                required
                autoFocus
              />

              <label htmlFor="project-description">
                Description <span>(optional)</span>
              </label>

              <textarea
                id="project-description"
                value={description}
                onChange={(event) =>
                  setDescription(event.target.value)
                }
                placeholder="What is this video about?"
                rows={3}
              />

              <div className="form-row">
                <div>
                  <label htmlFor="source-language">
                    Original language
                  </label>

                  <select
                    id="source-language"
                    value={sourceLanguage}
                    onChange={(event) =>
                      setSourceLanguage(event.target.value)
                    }
                  >
                    {languages.map((language) => (
                      <option
                        key={language.value}
                        value={language.value}
                      >
                        {language.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label htmlFor="target-language">
                    Dub into
                  </label>

                  <select
                    id="target-language"
                    value={targetLanguage}
                    onChange={(event) =>
                      setTargetLanguage(event.target.value)
                    }
                  >
                    {languages
                      .filter(
                        (language) => language.value !== 'auto',
                      )
                      .map((language) => (
                        <option
                          key={language.value}
                          value={language.value}
                        >
                          {language.label}
                        </option>
                      ))}
                  </select>
                </div>
              </div>

              <div className="modal-actions">
                <button
                  type="button"
                  className="cancel-button"
                  onClick={() => setShowCreate(false)}
                  disabled={creating}
                >
                  Cancel
                </button>

                <button
                  type="submit"
                  className="primary-button"
                  disabled={creating || !projectName.trim()}
                >
                  {creating ? (
                    <>
                      <RefreshCw
                        size={16}
                        className="spinning"
                      />
                      Creating…
                    </>
                  ) : (
                    <>
                      <Plus size={17} />
                      Create project
                    </>
                  )}
                </button>
              </div>
            </form>
          </section>
        </div>
      )}
    </main>
  )
}

export default App
