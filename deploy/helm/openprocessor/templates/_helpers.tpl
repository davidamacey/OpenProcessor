{{/* Names. The release name leads, so two releases in one namespace never collide. */}}
{{- define "op.fullname" -}}
{{- if contains .Chart.Name .Release.Name -}}
{{- .Release.Name | trunc 40 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 40 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "op.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}

{{/* selectorLabels: dict "root" $ "component" "api-py" */}}
{{- define "op.selectorLabels" -}}
app.kubernetes.io/name: {{ .root.Chart.Name }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/component: {{ .component }}
{{- end -}}

{{/* image: dict "root" $ "name" "openprocessor" -> repository/name:tag */}}
{{- define "op.image" -}}
{{- printf "%s/%s:%s" .root.Values.image.repository .name (default .root.Chart.AppVersion .root.Values.image.tag) -}}
{{- end -}}

{{- define "op.pullSecrets" -}}
{{- with .Values.image.pullSecrets }}
imagePullSecrets:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- end -}}

{{- define "op.secretName" -}}
{{- default (printf "%s-secrets" (include "op.fullname" .)) .Values.secrets.existingSecret -}}
{{- end -}}

{{- define "op.engineClientsSecretName" -}}
{{- default (printf "%s-engine-clients" (include "op.fullname" .)) .Values.secrets.engineClientsSecret -}}
{{- end -}}

{{/* The clients file the chart writes: the product alone, as an operator. */}}
{{- define "op.engineClientsToml" -}}
[[client]]
name = "openprocessor"
secret_file = "/run/secrets/op_engine/openprocessor"
max_class = "live"
max_in_flight = 512
mounts = ["landing", "source", "projects"]
operator = true
{{ end -}}

{{/*
The engine's address and the product's sign-in, for the pods that call it: dict "root" $ "class" "bulk".
Not part of op.commonEnv: db-migrate never calls the engine, and as a pre-upgrade hook it runs before an
upgrade has made the clients Secret.
*/}}
{{- define "op.engineEnv" -}}
- name: OP_FRAME_ENGINE_URL
  value: {{ include "op.fullname" .root }}-frame-engine:8001
- name: OP_FRAME_ENGINE_CLIENT
  value: openprocessor
- name: OP_FRAME_ENGINE_CLIENT_SECRET_FILE
  value: /run/secrets/op_engine/openprocessor
- name: OP_FRAME_ENGINE_QUEUE_CLASS
  value: {{ .class }}
{{- end -}}

{{- define "op.valkeyHost" -}}
{{- if eq .Values.valkey.mode "external" -}}{{ .Values.valkey.external.host }}{{- else -}}{{ include "op.fullname" . }}-valkey{{- end -}}
{{- end -}}

{{- define "op.valkeyPort" -}}
{{- if eq .Values.valkey.mode "external" -}}{{ .Values.valkey.external.port }}{{- else -}}6379{{- end -}}
{{- end -}}

{{/*
The components that call the segmenter over HTTP: the API (prompt test, activation, status), a reprocess (jobs) and
the open-vocabulary passes.
*/}}
{{- define "op.segmenterCallers" -}}
api-py,worker-jobs,worker-open-vocab
{{- end -}}

{{/* The broker URL: redis:// (or rediss:// for an external TLS Valkey), database 0. The password is a file. */}}
{{- define "op.queueUrl" -}}
{{- $scheme := "redis" -}}
{{- if and (eq .Values.valkey.mode "external") .Values.valkey.external.tls }}{{- $scheme = "rediss" -}}{{- end -}}
{{- printf "%s://%s:%v/%v" $scheme (include "op.valkeyHost" .) (include "op.valkeyPort" .) .Values.valkey.database -}}
{{- end -}}

{{- define "op.dbHost" -}}
{{- if eq .Values.postgresql.mode "external" -}}{{ .Values.postgresql.external.host }}{{- else -}}{{ include "op.fullname" . }}-postgres{{- end -}}
{{- end -}}

{{- define "op.dbPort" -}}
{{- if eq .Values.postgresql.mode "external" -}}{{ .Values.postgresql.external.port }}{{- else -}}5432{{- end -}}
{{- end -}}

{{/* The claim a volume uses: an existing claim, or the one this chart makes. dict "root" $ "key" "state" */}}
{{- define "op.claimName" -}}
{{- $p := index .root.Values.persistence .key -}}
{{- default (printf "%s-%s" (include "op.fullname" .root) .key) $p.existingClaim -}}
{{- end -}}

{{/* Pod-level security: non-root, the runtime's default seccomp profile. uid 1000 is `appuser` in every image of ours. */}}
{{- define "op.podSecurityContext" -}}
runAsNonRoot: true
runAsUser: {{ .Values.securityContext.runAsUser }}
runAsGroup: {{ .Values.securityContext.runAsGroup }}
fsGroup: {{ .Values.securityContext.fsGroup }}
seccompProfile:
  type: RuntimeDefault
{{- end -}}

{{- define "op.containerSecurityContext" -}}
allowPrivilegeEscalation: false
capabilities:
  drop:
    - ALL
{{- end -}}

{{/* Environment shared by the API and every Celery worker. Names are the compose file's. */}}
{{- define "op.commonEnv" -}}
- name: OP_STORAGE_URL
  value: {{ .Values.storage.url | quote }}
- name: OP_STORAGE_S3_ENDPOINT
  value: {{ .Values.storage.s3.endpoint | quote }}
- name: OP_STORAGE_S3_ALLOW_HTTP
  value: {{ .Values.storage.s3.allowHttp | quote }}
- name: OP_STORAGE_S3_REGION
  value: {{ .Values.storage.s3.region | quote }}
- name: OP_STORAGE_S3_ACCESS_KEY_ID_FILE
  value: /run/secrets/op_s3/access_key_id
- name: OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE
  value: /run/secrets/op_s3/secret_access_key
- name: OP_STORAGE_SCRATCH_ROOT
  value: /var/lib/openprocessor/scratch
- name: OP_PHOTO_PATH_URL
  value: http://{{ include "op.fullname" . }}-front:8001
- name: OP_API_LOOPBACK_URL
  value: http://{{ include "op.fullname" . }}-front:8000
- name: OP_DB_HOST
  value: {{ include "op.dbHost" . | quote }}
- name: OP_DB_PORT
  value: {{ include "op.dbPort" . | quote }}
- name: OP_DB_NAME
  value: {{ .Values.postgresql.database | quote }}
- name: OP_DB_APP_USER
  value: op_app
- name: OP_DB_APP_PASSWORD_FILE
  value: /run/secrets/op_pg/app_password
- name: OP_DB_VECTOR_PASSWORD_FILE
  value: /run/secrets/op_pg/vector_password
- name: OP_QUEUE_URL
  value: {{ include "op.queueUrl" . | quote }}
- name: OP_QUEUE_PASSWORD_FILE
  value: /run/secrets/op_valkey/password
- name: OP_SOURCE_ROOT
  value: /data/source
- name: PROMETHEUS_MULTIPROC_DIR
  value: /run/op-prom
- name: OP_CORE_ENCODER
  value: {{ .Values.config.coreEncoder | quote }}
- name: OP_LIBRARY_SECRETS_DIR
  value: /run/secrets/op_library
- name: OP_API_REPLICAS
  value: {{ include "op.apiReplicasForPools" . | quote }}
{{- range $k, $v := .Values.extraEnv }}
- name: {{ $k }}
  value: {{ $v | quote }}
{{- end }}
{{- end -}}

{{/* The pool shares divide by API_WORKERS * OP_API_REPLICAS, so the count is the HPA's ceiling, never the live count. */}}
{{- define "op.apiReplicasForPools" -}}
{{- if .Values.apiPy.autoscaling.enabled -}}{{ .Values.apiPy.autoscaling.maxReplicas }}{{- else -}}{{ .Values.apiPy.replicas }}{{- end -}}
{{- end -}}

{{/* Volumes and mounts every Python pod uses. Of the engine's clients Secret a caller gets its own key only. */}}
{{- define "op.commonVolumes" -}}
- name: secrets-pg
  secret:
    secretName: {{ include "op.secretName" . }}
    defaultMode: 0440
    items:
      - {key: app_password, path: app_password}
      - {key: vector_password, path: vector_password}
- name: secrets-valkey
  secret:
    secretName: {{ include "op.secretName" . }}
    defaultMode: 0440
    items:
      - {key: valkey_password, path: password}
- name: secrets-library
  secret:
    secretName: {{ include "op.secretName" . }}
    defaultMode: 0440
    items:
      - {key: library_token_key, path: token_key}
- name: secrets-engine
  secret:
    secretName: {{ include "op.engineClientsSecretName" . }}
    defaultMode: 0440
    items:
      - {key: openprocessor, path: openprocessor}
- name: secrets-s3
  secret:
    secretName: {{ default (printf "%s-s3" (include "op.fullname" .)) .Values.storage.s3.existingSecret }}
    optional: true
    defaultMode: 0440
- name: state
  persistentVolumeClaim:
    claimName: {{ include "op.claimName" (dict "root" . "key" "state") }}
- name: store
  persistentVolumeClaim:
    claimName: {{ include "op.claimName" (dict "root" . "key" "store") }}
{{ include "op.sourceVolume" . }}
- name: models
  persistentVolumeClaim:
    claimName: {{ include "op.claimName" (dict "root" . "key" "models") }}
- name: app-data
  emptyDir: {}
- name: hf-cache
  emptyDir: {}
- name: tmp
  emptyDir: {}
- name: prom
  emptyDir:
    medium: Memory
    sizeLimit: 64Mi
{{- end -}}

{{- define "op.commonMounts" -}}
- {name: secrets-pg, mountPath: /run/secrets/op_pg, readOnly: true}
- {name: secrets-valkey, mountPath: /run/secrets/op_valkey, readOnly: true}
- {name: secrets-library, mountPath: /run/secrets/op_library, readOnly: true}
- {name: secrets-s3, mountPath: /run/secrets/op_s3, readOnly: true}
- {name: secrets-engine, mountPath: /run/secrets/op_engine, readOnly: true}
- {name: state, mountPath: /var/lib/openprocessor}
- {name: store, mountPath: /data/store}
- {name: source, mountPath: /data/source, readOnly: true}
- {name: models, mountPath: /app/models}
- {name: app-data, mountPath: /app/data}
- {name: hf-cache, mountPath: /home/appuser/.cache/huggingface}
- {name: tmp, mountPath: /tmp}
- {name: prom, mountPath: /run/op-prom}
{{- end -}}

{{/* dict "old" <existing Secret data> "key" k "make" <new plain value> -> base64: the stored value when there is one, so an upgrade never rotates a password */}}
{{- define "op.keep" -}}
{{- index .old .key | default (.make | b64enc) -}}
{{- end -}}

{{/* The photo folder: a claim when one is named or made, else an empty volume (nothing to read). */}}
{{- define "op.sourceVolume" -}}
- name: source
{{- if or .Values.persistence.source.existingClaim .Values.persistence.source.create }}
  persistentVolumeClaim:
    claimName: {{ include "op.claimName" (dict "root" . "key" "source") }}
    readOnly: true
{{- else }}
  emptyDir: {}
{{- end }}
{{- end -}}
